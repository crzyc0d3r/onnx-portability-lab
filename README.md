# ONNX Portability Lab

A minimal, end-to-end demo of model portability with [ONNX](https://github.com/onnx/onnx):
train models in scikit-learn, export them to ONNX with
[sklearn-onnx](https://github.com/onnx/sklearn-onnx), and serve them with
[ONNX Runtime](https://github.com/microsoft/onnxruntime) — verifying along the
way that the exported graphs actually reproduce the original models.

## What ONNX is (and why it matters)

ONNX (Open Neural Network Exchange) is a framework-agnostic **intermediate
representation** for machine learning models. An `.onnx` file is a saved
computation graph built from a standardized operator set, with explicit tensor
shapes and dtypes, model metadata, and the learned weights baked in as graph
initializers. It is a description of *what to compute*, detached from the
library that produced it.

That separation is the point. Training frameworks (scikit-learn, PyTorch,
TensorFlow, ...) act as *exporters*: they translate their internal model
objects into the shared operator vocabulary. Production runtimes act as
*consumers*: ONNX Runtime loads the graph, applies graph-level optimizations
(constant folding, node fusion, redundant-op elimination), partitions the graph
across available **execution providers** (CPU, CUDA, TensorRT, ...), and
executes it. The team that trains a model and the system that serves it no
longer need to agree on a framework — or even a language.

## What this demo verifies

1. **Numerical parity.** `train_export.py` saves the sklearn test-set
   predictions and probabilities alongside the ONNX artifacts. `run_onnx.py`
   re-runs the same test rows through ONNX Runtime and reports the label
   agreement percentage and the maximum absolute probability difference.
   Expect ~100% label agreement with tiny float32-level probability drift.
2. **Latency comparison.** The sklearn models are also pickled at export time,
   so `run_onnx.py` can time *both* paths — sklearn `predict_proba` vs an
   ONNX Runtime session — on identical workloads: 200 single-row calls and
   repeated full-batch calls, reporting mean/p50/p95 per call. Single-row
   inference is where ONNX Runtime typically shines, since it skips most of
   the Python-side overhead.

## Honest caveats

- **Operator coverage is imperfect.** Not every estimator/op converts cleanly;
  exotic transformers or custom estimators may have no ONNX equivalent, and
  custom ops require writing your own converters and kernels.
- **Graph partitioning is heuristic.** The runtime decides which subgraphs go
  to which execution provider; the split is not always the one you would pick
  by hand, and performance can vary across providers and versions.
- **Numerical drift is possible.** Exported graphs usually run in float32 with
  reordered/fused ops, so probabilities can differ from the original model at
  the last few decimal places — which is exactly why the parity check exists.

## Code map

| File | Purpose |
| --- | --- |
| `train_export.py` | Trains LogisticRegression (in a StandardScaler pipeline) and RandomForestClassifier on the breast cancer dataset, reports accuracy, exports both to ONNX, pickles the sklearn models, and saves the test split plus reference predictions to `models/test_data.npz`. |
| `run_onnx.py` | Loads the `.onnx` files into ONNX Runtime CPU sessions, checks label/probability parity against the saved sklearn outputs, and benchmarks sklearn vs ONNX Runtime latency (single-row and full-batch). |
| `main.py` | Convenience runner: executes the train/export step, then the inference/benchmark step. |
| `requirements.txt` | The four dependencies: numpy, scikit-learn, skl2onnx, onnxruntime. |
| `.gitignore` | Keeps generated artifacts (`models/`, `*.onnx`, `*.npz`, `*.pkl`, caches) out of version control. |

## Pipeline

```mermaid
flowchart LR
    A[Breast cancer dataset] --> B[scikit-learn training\nLogReg pipeline + RandomForest]
    B --> C[skl2onnx export\nconvert_sklearn]
    C --> D[.onnx artifacts\nmodels/*.onnx]
    D --> E[onnxruntime\nInferenceSession CPU]
    E --> F[Parity check\nlabels + probabilities]
    E --> G[Latency benchmark\nsklearn vs ONNX Runtime]
```

## Running it

```bash
pip install -r requirements.txt
python main.py          # everything in one go
# or run the steps individually, in order:
python train_export.py
python run_onnx.py
```

### Sample output (abridged; your numbers will vary)

```
[logreg] test accuracy: 0.9790
[logreg] exported ONNX graph -> models/logreg.onnx
[random_forest] test accuracy: 0.9580
...
[logreg] parity check
  label agreement (ONNX vs sklearn): 100.00%
  max abs probability difference:    2.384e-07

[logreg] latency benchmark (ms per call)
  workload               engine            mean       p50       p95
  --------------------------------------------------------------
  single-row             sklearn         0.2100    0.2000    0.3100
  single-row             onnxruntime     0.0150    0.0140    0.0210
  batch (143 rows)       sklearn         0.2500    0.2400    0.3300
  batch (143 rows)       onnxruntime     0.0300    0.0280    0.0450
```
