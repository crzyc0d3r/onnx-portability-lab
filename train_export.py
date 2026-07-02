"""Train two scikit-learn classifiers and export them to ONNX.

Steps:
1. Load the breast cancer dataset and split into train/test.
2. Train a LogisticRegression (inside a StandardScaler pipeline) and a
   RandomForestClassifier, reporting test accuracy for each.
3. Convert both models to ONNX with skl2onnx and save the artifacts.
4. Persist the test split, the sklearn predictions/probabilities, and the
   pickled sklearn models so the inference script is fully self-contained.
"""

from __future__ import annotations

import os
import pickle

import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
RANDOM_STATE = 42


def build_models() -> dict:
    """Return the two estimators to train, keyed by artifact name."""
    logreg = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return {"logreg": logreg, "random_forest": forest}


def export_to_onnx(model, n_features: int, path: str) -> None:
    """Convert a fitted sklearn model to ONNX and write it to disk.

    The input signature is a float32 tensor of shape [None, n_features]:
    the batch dimension is left dynamic so the same graph serves both
    single-row and batched requests.
    """
    initial_types = [("float_input", FloatTensorType([None, n_features]))]
    # zipmap=False makes the probability output a plain float tensor instead
    # of a list of dicts, which keeps the parity check simple.
    onnx_model = convert_sklearn(
        model,
        initial_types=initial_types,
        options={"zipmap": False},
    )
    with open(path, "wb") as f:
        f.write(onnx_model.SerializeToString())


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)

    data = load_breast_cancer()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    n_features = X.shape[1]
    print(f"Dataset: breast cancer | {X.shape[0]} rows, {n_features} features")
    print(f"Train/test split: {X_train.shape[0]} / {X_test.shape[0]} rows\n")

    models = build_models()
    saved = {"X_test": X_test, "y_test": y_test}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"[{name}] test accuracy: {acc:.4f}")

        # ONNX artifact
        onnx_path = os.path.join(MODELS_DIR, f"{name}.onnx")
        export_to_onnx(model, n_features, onnx_path)
        print(f"[{name}] exported ONNX graph -> {onnx_path}")

        # Pickled sklearn model for the latency comparison in run_onnx.py
        pkl_path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(model, f)
        print(f"[{name}] pickled sklearn model -> {pkl_path}\n")

        # Reference predictions so parity can be checked without retraining
        saved[f"{name}_pred"] = preds.astype(np.int64)
        saved[f"{name}_proba"] = proba.astype(np.float32)

    npz_path = os.path.join(MODELS_DIR, "test_data.npz")
    np.savez(npz_path, **saved)
    print(f"Saved test split + sklearn reference outputs -> {npz_path}")


if __name__ == "__main__":
    main()
