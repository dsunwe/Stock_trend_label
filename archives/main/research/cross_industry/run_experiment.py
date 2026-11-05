#!/usr/bin/env python3
"""Run the frozen cross-industry protocol with resumable, hash-bound task files.

No algorithm settings are accepted on the command line. The original-three
implementation gate and the full sample therefore run the identical design.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from prepare_inputs import FEATURES, build_splits, class_counts

HERE = Path(__file__).resolve().parent
DATE_COLUMNS = ["Date", "ActualLabelEnd", "AdministrativeEnd"]
PREDICTION_COLUMNS = ["Asset", "Period", "Fold", "Label", "Model", "Representation", "Input",
                      "Date", "Actual", "Probability", "Prediction"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def date_text(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def verify_frozen_files() -> dict:
    freeze_path = HERE / "freeze_manifest.json"
    freeze = json.loads(freeze_path.read_text())
    count = 0
    for section in ("source_files", "data_and_audit_files"):
        for relative, record in freeze[section].items():
            path = HERE / relative
            if not path.is_file() or path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
                raise AssertionError(f"Frozen file changed or missing: {relative}")
            count += 1
    versions = {}
    for line in (HERE / "requirements.txt").read_text().splitlines():
        name, expected = line.strip().split("==")
        actual = version(name)
        if actual != expected:
            raise AssertionError(f"Runtime differs from fixed dependencies: {name} {actual} != {expected}")
        versions[name] = actual
    if not json.loads((HERE / "newaudit/design_validation.json").read_text())["passed"]:
        raise AssertionError("Prepared-input validation did not pass")
    if not json.loads((HERE / "data_readiness.json").read_text())["data_accepted"]:
        raise AssertionError("Data snapshot not accepted")
    return {"freeze_manifest_sha256": sha256(freeze_path), "verified_frozen_files": count,
            "engine_sha256": sha256(Path(__file__)),
            "preparation_code_sha256": sha256(HERE / "prepare_inputs.py"),
            "protocol_sha256": sha256(HERE / "protocol.json"),
            "versions": versions, "python": platform.python_version()}


@lru_cache(maxsize=32)
def load_frame(asset: str) -> pd.DataFrame:
    path = HERE / "newdata/model_inputs" / f"{asset}.csv"
    return pd.read_csv(path, parse_dates=DATE_COLUMNS, float_precision="round_trip")


def normalized_splits(frame: pd.DataFrame, plan: dict) -> list[dict]:
    records = build_splits(frame, plan)
    class_counts(frame, records)
    for record in records:
        record["period"] = "development" if record["period"] == "development_oof" else "audit"
        record["fold"] = record["outer_fold"] or 6
    return records


def verify_calendars(assets: list[str], plan: dict) -> dict:
    reference = None
    frozen = json.loads((HERE / "newaudit/design_validation.json").read_text())["split_definitions"]
    for asset in assets:
        frame = load_frame(asset)
        actual = build_splits(frame, plan)
        if actual != frozen:
            raise AssertionError(f"Reconstructed split records differ from frozen input audit: {asset}")
        class_counts(frame, actual)
        calendar = frame[["Date", "Phase", "ActualLabelEnd", "AdministrativeEnd"]]
        if reference is None:
            reference = calendar
        elif not calendar.equals(reference):
            raise AssertionError(f"Different evaluation calendar for {asset}")
    return {"assets_checked": len(assets), "outer_splits_per_asset": 6,
            "inner_splits_per_asset": 18, "class_and_boundary_checks_passed": True}


def raw_input(frame: pd.DataFrame, label: str, representation: str, input_set: str) -> pd.DataFrame:
    """Deterministic origin-only representation; learned transforms stay in pipeline."""
    s_column = "S" if label == "L1" else "S_L2"
    result = pd.DataFrame({"S": frame[s_column].to_numpy(float)}, index=frame.index)
    if representation == "sensitivity":
        if label != "L1":
            raise AssertionError("No L2 sensitivity comparison was specified")
        result["LogVolatility"] = np.log(np.maximum(frame.Volatility_20.to_numpy(float), 1e-12))
        if input_set == "M1":
            for name in FEATURES:
                if name != "Volatility_20":
                    result[name] = frame[name].to_numpy(float)
    elif representation == "main":
        if input_set == "M1":
            for name in FEATURES:
                result[name] = frame[name].to_numpy(float)
    else:
        raise AssertionError(f"Unknown representation {representation}")
    if np.isinf(result.to_numpy()).any() or result.isna().all(axis=0).any():
        raise AssertionError("Invalid model input (infinity or all-missing column)")
    return result


def make_estimator(task: dict, candidate: dict, plan: dict) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if task["model"] == "LR":
        if task["representation"] == "sensitivity":
            steps.append(("representation", ColumnTransformer([
                ("spline", SplineTransformer(n_knots=4, degree=3, knots="quantile",
                                             include_bias=False, extrapolation="constant"), [0])
            ], remainder="passthrough", sparse_threshold=0)))
        steps.append(("scaler", StandardScaler()))
        settings = dict(plan["training"]["LR"]["fixed"], **candidate, class_weight="balanced")
        steps.append(("estimator", LogisticRegression(**settings)))
    elif task["model"] == "XGBoost":
        settings = dict(plan["training"]["XGBoost"]["fixed"], **candidate)
        steps.append(("estimator", XGBClassifier(**settings)))
    else:
        raise AssertionError("Only tuned LR/XGBoost tasks have fitted pipelines")
    return Pipeline(steps)


def fit_pipeline(task: dict, candidate: dict, frame: pd.DataFrame,
                 indices: list[int], plan: dict) -> tuple[Pipeline, dict]:
    train = frame.iloc[indices]
    x = raw_input(train, task["label"], task["representation"], task["input"])
    y = train[f'Label{task["label"]}'].to_numpy(int)
    counts = np.bincount(y, minlength=2)
    if len(counts) != 2 or not (counts > 0).all():
        raise AssertionError("Training subset does not contain both classes")
    estimator = make_estimator(task, candidate, plan)
    fit_args = {}
    if task["model"] == "XGBoost":
        fit_args["estimator__sample_weight"] = compute_sample_weight("balanced", y)
    start = time.monotonic()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        estimator.fit(x, y, **fit_args)
    warning_records = sorted(set((w.category.__name__, str(w.message)) for w in captured))
    if any(issubclass(w.category, ConvergenceWarning) for w in captured):
        raise AssertionError("LR convergence warning; do not accept partially converged task")
    if not np.array_equal(estimator.classes_, np.array([0, 1])):
        raise AssertionError("Unexpected class ordering")
    imputer = estimator.named_steps["imputer"]
    expected_medians = np.nanmedian(x.to_numpy(), axis=0)
    if not np.allclose(imputer.statistics_, expected_medians, rtol=1e-12, atol=1e-12):
        raise AssertionError("Imputer does not reflect this training subset")
    record = {"train_count": len(train), "train_start": date_text(train.Date.iloc[0]),
              "train_end": date_text(train.Date.iloc[-1]),
              "max_train_actual_label_end": date_text(train.ActualLabelEnd.max()),
              "max_train_administrative_end": date_text(train.AdministrativeEnd.max()),
              "train_date_sha256": hashlib.sha256("\n".join(train.Date.dt.strftime("%Y-%m-%d")).encode()).hexdigest(),
              "class_counts": counts.tolist(), "class_weights": (len(train) / (2 * counts)).tolist(),
              "input_columns": x.columns.tolist(), "imputer_statistics": imputer.statistics_.tolist(),
              "warnings": [{"category": c, "message": m} for c, m in warning_records],
              "seconds": time.monotonic() - start}
    if task["model"] == "LR":
        # This check is separate from the pipeline fit and sees only the supplied train rows.
        transformed = imputer.transform(x)
        if "representation" in estimator.named_steps:
            rep = estimator.named_steps["representation"]
            transformed = rep.transform(transformed)
            record["spline_knots_with_boundary_extensions"] = rep.named_transformers_["spline"].bsplines_[0].t.tolist()
        scaler = estimator.named_steps["scaler"]
        if not np.allclose(scaler.mean_, transformed.mean(axis=0), rtol=1e-12, atol=1e-12):
            raise AssertionError("Scaler does not reflect this training subset")
        record["scaler_mean"] = scaler.mean_.tolist()
        record["scaler_scale"] = scaler.scale_.tolist()
        record["n_iter"] = estimator.named_steps["estimator"].n_iter_.tolist()
        if max(record["n_iter"]) >= plan["training"]["LR"]["fixed"]["max_iter"]:
            raise AssertionError("LR reached maximum iteration count")
    else:
        record["boosted_rounds"] = estimator.named_steps["estimator"].get_booster().num_boosted_rounds()
        if record["boosted_rounds"] != plan["training"]["XGBoost"]["fixed"]["n_estimators"]:
            raise AssertionError("Unexpected boosted-round count")
    return estimator, record


def probability(estimator: Pipeline, x: pd.DataFrame) -> np.ndarray:
    p = estimator.predict_proba(x)[:, 1].astype(float)
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise AssertionError("Invalid prediction probability")
    return p


def task_id(task: dict) -> str:
    return "__".join([task["asset"], task["period"], f'f{task["fold"]}', task["label"],
                      task["model"], task["representation"], task["input"]])


def enumerate_tasks(assets: list[str], plan: dict) -> list[dict]:
    tasks = []
    for asset in assets:
        for split in normalized_splits(load_frame(asset), plan):
            base = {"asset": asset, "period": split["period"], "fold": split["fold"]}
            for model in ("LR", "XGBoost"):
                for representation, label, input_set in [
                    ("main", "L1", "M0"), ("main", "L1", "M1"), ("main", "L2", "M1"),
                    ("sensitivity", "L1", "M0"), ("sensitivity", "L1", "M1")]:
                    tasks.append(dict(base, model=model, representation=representation, label=label, input=input_set))
            tasks.append(dict(base, model="Constant", representation="main", label="L2", input="M0"))
    return tasks


def cached_metadata(directory: Path, task: dict, fingerprint: str) -> dict | None:
    path = directory / "metadata.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    if meta.get("complete") is not True or meta["task"] != task or meta["run_fingerprint"] != fingerprint:
        raise AssertionError(f"Incompatible checkpoint {directory.name}")
    for file, key in [("predictions.csv", "predictions_sha256")]:
        if not (directory / file).is_file() or sha256(directory / file) != meta[key]:
            raise AssertionError(f"Checkpoint file changed: {directory / file}")
    if task["model"] != "Constant" and sha256(directory / "model.joblib") != meta["model_sha256"]:
        raise AssertionError(f"Checkpoint estimator changed: {directory.name}")
    return meta


def run_task(payload: tuple[dict, dict, str, str]) -> dict:
    task, plan, output_string, fingerprint = payload
    directory = Path(output_string) / "tasks" / task_id(task)
    existing = cached_metadata(directory, task, fingerprint)
    if existing is not None:
        return {"task_id": task_id(task), "status": "cached", "fits": 0}
    directory.mkdir(parents=True, exist_ok=True)
    frame = load_frame(task["asset"])
    splits = normalized_splits(frame, plan)
    split = next(s for s in splits if s["period"] == task["period"] and s["fold"] == task["fold"])
    train_indices, test_indices = split["train_origin_indices"], split["test_origin_indices"]
    test = frame.iloc[test_indices]
    x_test = raw_input(test, task["label"], task["representation"], task["input"])
    meta = {"task": task, "run_fingerprint": fingerprint, "started_utc": now(), "complete": False,
            "input_file": f'newdata/model_inputs/{task["asset"]}.csv',
            "input_sha256": sha256(HERE / "newdata/model_inputs" / f'{task["asset"]}.csv'),
            "split_record": {k: v for k, v in split.items() if k != "inner_splits"},
            "inner_split_records": split["inner_splits"], "threshold": plan["training"]["threshold"]}
    if task["model"] == "Constant":
        p = np.full(len(test), 0.5)
        meta.update({"fit_count": 0, "constant": {"p_up": 0.5, "prediction": 1,
                   "reason": "Exact class-balanced intercept-only L2 comparator; no fitted parameters"}})
    else:
        records = []
        for index, candidate in enumerate(plan["training"][task["model"]]["candidates"]):
            scores, fits = [], []
            for inner in split["inner_splits"]:
                estimator, fit_record = fit_pipeline(task, candidate, frame, inner["train_origin_indices"], plan)
                validation = frame.iloc[inner["test_origin_indices"]]
                x_val = raw_input(validation, task["label"], task["representation"], task["input"])
                p_val = probability(estimator, x_val)
                y_val = validation[f'Label{task["label"]}'].to_numpy(int)
                score = float(balanced_accuracy_score(y_val, p_val >= plan["training"]["threshold"]))
                scores.append(score)
                fits.append(fit_record)
            records.append({"index": index, "parameters": candidate, "fold_scores": scores,
                            "mean_score": float(np.mean(scores)), "fit_records": fits})
        best = max(r["mean_score"] for r in records)
        selected = next(r for r in records if r["mean_score"] >= best - 1e-12)
        estimator, final_fit = fit_pipeline(task, selected["parameters"], frame, train_indices, plan)
        p = probability(estimator, x_test)
        model_path = directory / "model.joblib"
        temporary = directory / "model.joblib.tmp"
        joblib.dump(estimator, temporary, compress=3)
        temporary.replace(model_path)
        replay = probability(joblib.load(model_path), x_test)
        if not np.array_equal(p, replay):
            raise AssertionError(f"Saved-estimator replay mismatch {task_id(task)}")
        meta.update({"candidates": records, "selected_candidate_index": selected["index"],
                     "selected_parameters": selected["parameters"], "final_fit": final_fit,
                     "fit_count": 13, "model_sha256": sha256(model_path), "replay_exact": True})
    predictions = pd.DataFrame({"Asset": task["asset"], "Period": task["period"], "Fold": task["fold"],
        "Label": task["label"], "Model": task["model"], "Representation": task["representation"],
        "Input": task["input"], "Date": test.Date.dt.strftime("%Y-%m-%d").to_numpy(),
        "Actual": test[f'Label{task["label"]}'].to_numpy(int), "Probability": p,
        "Prediction": (p >= plan["training"]["threshold"]).astype(int)})[PREDICTION_COLUMNS]
    temporary = directory / "predictions.csv.tmp"
    predictions.to_csv(temporary, index=False, float_format="%.17g")
    temporary.replace(directory / "predictions.csv")
    meta.update({"prediction_rows": len(predictions), "predictions_sha256": sha256(directory / "predictions.csv"),
                 "completed_utc": now(), "complete": True})
    write_json(directory / "metadata.json", meta)
    return {"task_id": task_id(task), "status": "fitted" if task["model"] != "Constant" else "constant", "fits": meta["fit_count"]}


def context_predictions(assets: list[str], plan: dict) -> pd.DataFrame:
    records = []
    for asset in assets:
        frame = load_frame(asset)
        for split in normalized_splits(frame, plan):
            train = frame.iloc[split["train_origin_indices"]]
            test = frame.iloc[split["test_origin_indices"]]
            for label in ("L1", "L2"):
                counts = np.bincount(train[f"Label{label}"].to_numpy(int), minlength=2)
                majority = int(counts[1] >= counts[0])
                baselines = {"TrainingMajority": np.full(len(test), majority, dtype=int)}
                if label == "L1":
                    baselines["KnownComponentRule"] = (test.S.to_numpy() > 0).astype(int)
                for model, prediction in baselines.items():
                    records.append(pd.DataFrame({"Asset": asset, "Period": split["period"], "Fold": split["fold"],
                        "Label": label, "Model": model, "Representation": "context", "Input": "context",
                        "Date": test.Date.dt.strftime("%Y-%m-%d").to_numpy(),
                        "Actual": test[f"Label{label}"].to_numpy(int), "Probability": prediction.astype(float),
                        "Prediction": prediction})[PREDICTION_COLUMNS])
    return pd.concat(records, ignore_index=True)


def collect(output: Path, tasks: list[dict], fingerprint: str, assets: list[str], plan: dict) -> dict:
    frames, fits = [], 0
    for task in tasks:
        directory = output / "tasks" / task_id(task)
        meta = cached_metadata(directory, task, fingerprint)
        if meta is None:
            raise AssertionError(f"Incomplete task at collection: {task_id(task)}")
        fits += meta["fit_count"]
        frame = pd.read_csv(directory / "predictions.csv", float_precision="round_trip")
        if task["model"] == "Constant":
            for model in ("LR", "XGBoost"):
                copy = frame.copy()
                copy["Model"] = model
                frames.append(copy)
        else:
            frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    key = PREDICTION_COLUMNS[:8]
    if predictions.duplicated(key).any():
        raise AssertionError("Duplicate prediction identity")
    predictions = predictions.sort_values(key).reset_index(drop=True)
    expected = len(assets) * (1250 + 406) * 12
    if len(predictions) != expected:
        raise AssertionError(f"Unexpected model prediction count {len(predictions)} != {expected}")
    predictions.to_csv(output / "all_predictions.csv", index=False, float_format="%.17g")
    context = context_predictions(assets, plan)
    context.to_csv(output / "context_predictions.csv", index=False, float_format="%.17g")
    summary = {"completed_utc": now(), "complete_for_requested_assets": True,
        "complete_all_25": len(assets) == 25, "assets": assets, "tasks": len(tasks),
        "tuned_tasks": sum(t["model"] != "Constant" for t in tasks),
        "constant_tasks": sum(t["model"] == "Constant" for t in tasks), "total_fit_count": fits,
        "prediction_rows": len(predictions), "context_rows": len(context), "run_fingerprint": fingerprint,
        "all_predictions_sha256": sha256(output / "all_predictions.csv"),
        "context_predictions_sha256": sha256(output / "context_predictions.csv")}
    write_json(output / "run_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    plan = json.loads((HERE / "protocol.json").read_text())
    sample = json.loads((HERE / "sample_manifest.json").read_text())
    assets = args.assets or sample["all_assets"]
    if len(assets) != len(set(assets)) or not set(assets).issubset(sample["all_assets"]):
        parser.error("--assets must contain unique members of the frozen sample")
    # Always validate the whole frozen snapshot, even for the original-three gate.
    identity = verify_frozen_files()
    boundary_report = verify_calendars(assets, plan)
    fingerprint = canonical_hash(identity)
    tasks = enumerate_tasks(assets, plan)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "identity": identity, "boundary_checks": boundary_report,
              "assets": assets, "tasks": len(tasks),
              "tuned_tasks": sum(t["model"] != "Constant" for t in tasks),
              "constant_tasks": sum(t["model"] == "Constant" for t in tasks),
              "planned_fits": 13 * sum(t["model"] != "Constant" for t in tasks)}))
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["run_fingerprint"] != fingerprint:
            raise AssertionError("Cannot resume after a change to engine, frozen data/design or environment")
    else:
        repo = HERE.parent.parent
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
        manifest = {"created_utc": now(), "run_fingerprint": fingerprint, "identity": identity,
            "git_commit_at_launch": commit, "git_status_at_launch": status,
            "all_fixed_assets": sample["all_assets"], "source": "Frozen protocol; model results cannot change sample or settings",
            "thread_environment": {name: os.environ[name] for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
        write_json(manifest_path, manifest)
    pending = [task for task in tasks if cached_metadata(output / "tasks" / task_id(task), task, fingerprint) is None]
    print(json.dumps({"status": "starting", "assets": assets, "tasks": len(tasks),
                     "cached": len(tasks) - len(pending), "pending": len(pending), "workers": args.workers}), flush=True)
    completed = len(tasks) - len(pending)
    payloads = [(task, plan, str(output), fingerprint) for task in pending]
    if args.workers == 1:
        for payload in payloads:
            result = run_task(payload)
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(json.dumps({"completed": completed, "total": len(tasks), "latest": result["task_id"]}), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = [executor.submit(run_task, payload) for payload in payloads]
            for future in as_completed(futures):
                result = future.result()
                completed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    print(json.dumps({"completed": completed, "total": len(tasks), "latest": result["task_id"]}), flush=True)
    # Recheck immutability after all work and before publishing the combined table.
    if verify_frozen_files() != identity:
        raise AssertionError("Engine/input/environment identity changed while training")
    print(json.dumps(collect(output, tasks, fingerprint, assets, plan)), flush=True)


if __name__ == "__main__":
    main()
