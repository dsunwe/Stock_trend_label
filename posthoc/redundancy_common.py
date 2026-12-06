"""Shared helpers for the post hoc redundancy analyses (null simulation and placebo features).

Model fitting reuses the frozen engine in archives/main/research/cross_industry/run_experiment.py
(fit_pipeline, raw_input, probability, normalized_splits) and repeats run_task's candidate selection
step by step: four candidates, three inner folds, mean inner balanced accuracy, first candidate within
1e-12 of the best, refit on the outer training rows, prediction of the outer test rows at threshold 0.5.
Nothing under archives/ is written.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "archives/main/research/cross_industry"
SAVED = ROOT / "archives/main"
if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))

sys.dont_write_bytecode = True
import prepare_inputs as pi  # noqa: E402  frozen preparation code
import run_experiment as rx  # noqa: E402  frozen fitting engine

PLAN = json.loads((STUDY / "protocol.json").read_text())
SAMPLE = json.loads((STUDY / "sample_manifest.json").read_text())
ASSETS = list(SAMPLE["expansion_assets"])          # the additional 22 stocks of the primary analysis
MODELS = ("LR", "XGBoost")
FEATURES = list(pi.FEATURES)
THRESHOLD = PLAN["training"]["threshold"]
SEED_BASE = 20261204


def verify_environment():
    """Stop unless the pinned packages and the frozen files are in place (same check as the engine)."""
    if os.environ.get("REDUNDANCY_TEST_UNPINNED") == "1":     # development test only, never for results
        return {"unpinned_test": True}
    return rx.verify_frozen_files()


def l1_task(asset, split, model, input_set):
    return {"asset": asset, "period": split["period"], "fold": split["fold"], "model": model,
            "representation": "main", "label": "L1", "input": input_set}


def tuned_predictions(task, frame, split, plan=PLAN):
    """Candidate selection and final fit exactly as run_experiment.run_task, without writing files."""
    candidates = plan["training"][task["model"]]["candidates"]
    means = []
    for candidate in candidates:
        scores = []
        for inner in split["inner_splits"]:
            estimator, _ = rx.fit_pipeline(task, candidate, frame, inner["train_origin_indices"], plan)
            validation = frame.iloc[inner["test_origin_indices"]]
            x_val = rx.raw_input(validation, task["label"], task["representation"], task["input"])
            p_val = rx.probability(estimator, x_val)
            y_val = validation[f'Label{task["label"]}'].to_numpy(int)
            scores.append(float(balanced_accuracy_score(y_val, p_val >= plan["training"]["threshold"])))
        means.append(float(np.mean(scores)))
    best = max(means)
    index = next(i for i, m in enumerate(means) if m >= best - 1e-12)
    estimator, _ = rx.fit_pipeline(task, candidates[index], frame, split["train_origin_indices"], plan)
    test = frame.iloc[split["test_origin_indices"]]
    p = rx.probability(estimator, rx.raw_input(test, task["label"], task["representation"], task["input"]))
    return test, p, index


def fold_record(y, p):
    """Confusion counts and ROC-AUC of one set of test predictions."""
    y = np.asarray(y, int)
    pred = (np.asarray(p) >= THRESHOLD).astype(int)
    return {"n": int(len(y)), "n_pos": int(y.sum()), "tp": int(((pred == 1) & (y == 1)).sum()),
            "tn": int(((pred == 0) & (y == 0)).sum()), "auc": float(roc_auc_score(y, p))}


def write_csv_atomic(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        frame.to_csv(temp, index=False, float_format="%.17g")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def package_versions():
    from importlib.metadata import version
    import platform
    names = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib"]
    out = {"python": platform.python_version()}
    for name in names:
        try:
            out[name] = version(name)
        except Exception:                                      # noqa: BLE001
            out[name] = None
    return out
