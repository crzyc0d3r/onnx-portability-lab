"""Load exported ONNX models, verify parity with sklearn, and benchmark.

Reads the artifacts produced by train_export.py:
- models/<name>.onnx        ONNX computation graphs
- models/<name>.pkl         pickled sklearn models (for latency comparison)
- models/test_data.npz      test split + sklearn reference predictions

Parity: compares ONNX Runtime predicted labels and probabilities against
the sklearn outputs saved at export time. Latency: times single-row and
full-batch inference through both sklearn and ONNX Runtime on identical
workloads and prints a comparison table.
"""

from __future__ import annotations

import os
import pickle
import time

import numpy as np
import onnxruntime as ort

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_NAMES = ("logreg", "random_forest")
N_SINGLE_ROW_RUNS = 200


def load_artifacts():
    """Load the npz test bundle, ONNX sessions, and pickled sklearn models."""
    npz_path = os.path.join(MODELS_DIR, "test_data.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"{npz_path} not found. Run train_export.py first."
        )
    bundle = np.load(npz_path)

    sessions = {}
    sk_models = {}
    for name in MODEL_NAMES:
        onnx_path = os.path.join(MODELS_DIR, f"{name}.onnx")
        sessions[name] = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        pkl_path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(pkl_path, "rb") as f:
            sk_models[name] = pickle.load(f)
    return bundle, sessions, sk_models


def onnx_predict(session: ort.InferenceSession, X: np.ndarray):
    """Run the ONNX graph and return (labels, probabilities)."""
    input_name = session.get_inputs()[0].name
    labels, probs = session.run(None, {input_name: X.astype(np.float32)})
    return np.asarray(labels).ravel(), np.asarray(probs)


def check_parity(name: str, session, bundle) -> None:
    """Compare ONNX Runtime outputs to the saved sklearn reference outputs."""
    X_test = bundle["X_test"]
    sk_pred = bundle[f"{name}_pred"]
    sk_proba = bundle[f"{name}_proba"]

    ort_pred, ort_proba = onnx_predict(session, X_test)

    agreement = float(np.mean(ort_pred == sk_pred)) * 100.0
    max_abs_diff = float(np.max(np.abs(ort_proba - sk_proba)))

    print(f"[{name}] parity check")
    print(f"  label agreement (ONNX vs sklearn): {agreement:.2f}%")
    print(f"  max abs probability difference:    {max_abs_diff:.3e}")


def time_calls(fn, n_runs: int) -> np.ndarray:
    """Call fn() n_runs times and return per-call latencies in milliseconds."""
    latencies = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        start = time.perf_counter()
        fn()
        latencies[i] = (time.perf_counter() - start) * 1000.0
    return latencies


def summarize(latencies: np.ndarray) -> tuple[float, float, float]:
    """Return (mean, p50, p95) in milliseconds."""
    return (
        float(np.mean(latencies)),
        float(np.percentile(latencies, 50)),
        float(np.percentile(latencies, 95)),
    )


def benchmark(name: str, session, sk_model, bundle) -> None:
    """Time single-row and full-batch inference for sklearn vs ONNX Runtime."""
    X_test = bundle["X_test"]
    row = X_test[:1]
    input_name = session.get_inputs()[0].name

    # Warm-up so first-call overhead does not pollute the numbers.
    sk_model.predict_proba(row)
    session.run(None, {input_name: row})

    workloads = [
        ("single-row", row, N_SINGLE_ROW_RUNS),
        (f"batch ({X_test.shape[0]} rows)", X_test, 50),
    ]

    print(f"[{name}] latency benchmark (ms per call)")
    header = f"  {'workload':<22} {'engine':<12} {'mean':>9} {'p50':>9} {'p95':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, X, n_runs in workloads:
        sk_lat = time_calls(lambda X=X: sk_model.predict_proba(X), n_runs)
        ort_lat = time_calls(
            lambda X=X: session.run(None, {input_name: X}), n_runs
        )
        for engine, lat in (("sklearn", sk_lat), ("onnxruntime", ort_lat)):
            mean, p50, p95 = summarize(lat)
            print(
                f"  {label:<22} {engine:<12} {mean:>9.4f} {p50:>9.4f} {p95:>9.4f}"
            )
    print()


def main() -> None:
    bundle, sessions, sk_models = load_artifacts()
    print(
        f"Loaded {len(sessions)} ONNX sessions "
        f"(providers={sessions[MODEL_NAMES[0]].get_providers()})\n"
    )

    for name in MODEL_NAMES:
        check_parity(name, sessions[name], bundle)
        print()

    for name in MODEL_NAMES:
        benchmark(name, sessions[name], sk_models[name], bundle)


if __name__ == "__main__":
    main()
