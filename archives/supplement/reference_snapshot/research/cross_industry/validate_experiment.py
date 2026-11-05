#!/usr/bin/env python3
"""Independent checks of completed experiment artifacts, without model fitting.

This verifier imports neither the training engine nor the statistics engine.
Saved model replay uses only the locally generated and hash-checked joblib files.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import SplineTransformer

HERE = Path(__file__).resolve().parent
FEATURES = ["Daily_Return", "Momentum_5", "EMA8_13_State", "Volatility_20", "Drawdown", "Volume_Ratio"]
KEYS = ["Asset", "Period", "Fold", "Label", "Model", "Representation", "Input", "Date"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


class Audit:
    def __init__(self):
        self.checks = 0
        self.failures = []

    def require(self, condition, message):
        self.checks += 1
        if not bool(condition):
            self.failures.append(message)
            raise AssertionError(message)

    def near(self, actual, expected, message, tol=1e-12):
        self.require(np.allclose(actual, expected, rtol=tol, atol=tol, equal_nan=True), message)


def matrix(frame, task):
    # Reconstructed independently, including the order passed to the fitted model.
    result = pd.DataFrame({"S": frame["S" if task["label"] == "L1" else "S_L2"].to_numpy()}, index=frame.index)
    if task["representation"] == "sensitivity":
        result["LogVolatility"] = np.log(np.clip(frame.Volatility_20.to_numpy(), 1e-12, None))
        features = [name for name in FEATURES if name != "Volatility_20"]
    else:
        features = FEATURES
    if task["input"] == "M1":
        for name in features:
            result[name] = frame[name].to_numpy()
    return result


def independent_splits(frame, plan):
    result = {}
    d = plan["calendar_design"]
    specs = [dict(row, period="development") for row in d["outer_folds"]]
    specs.append(dict(fold=6, period="audit", train_start=d["development_origins"][0],
                      train_end=d["development_origins"][1], test_start=d["retrospective_audit_origins"][0],
                      test_end=d["retrospective_audit_origins"][1], train_rows=2045, test_rows=406))
    for spec in specs:
        tr = np.flatnonzero(frame.Date.between(spec["train_start"], spec["train_end"]))
        te = np.flatnonzero(frame.Date.between(spec["test_start"], spec["test_end"]))
        inner = [(tr[:len(tr)-375+125*k-6], tr[len(tr)-375+125*k:len(tr)-250+125*k]) for k in range(3)]
        result[spec["period"], spec["fold"]] = (tr, te, inner)
    return result


def verify_split(a, frame, tr, te, record, prefix):
    a.require(record["train_origin_indices"] == tr.tolist(), prefix + ": training indices")
    a.require(record["test_origin_indices"] == te.tolist(), prefix + ": test indices")
    a.require(frame.iloc[tr].AdministrativeEnd.max() < frame.iloc[te].Date.min(), prefix + ": administrative endpoint")
    a.require(frame.iloc[tr].ActualLabelEnd.max() < frame.iloc[te].Date.min(), prefix + ": actual label endpoint")
    for key, value in [("train_rows", len(tr)), ("test_rows", len(te)), ("train_start", frame.iloc[tr].Date.iloc[0]),
                       ("train_end", frame.iloc[tr].Date.iloc[-1]), ("test_start", frame.iloc[te].Date.iloc[0]),
                       ("test_end", frame.iloc[te].Date.iloc[-1])]:
        a.require(record[key] == value, prefix + ": " + key)


def verify_fit_record(a, frame, task, indices, fit, prefix):
    train = frame.iloc[indices]
    x = matrix(train, task)
    counts = np.bincount(train["Label" + task["label"]].to_numpy(int), minlength=2)
    a.require(np.all(counts > 0), prefix + ": both training classes")
    a.require(fit["train_count"] == len(train), prefix + ": fit rows")
    a.require(fit["train_start"] == train.Date.iloc[0] and fit["train_end"] == train.Date.iloc[-1], prefix + ": fit bounds")
    a.require(fit["train_date_sha256"] == hashlib.sha256("\n".join(train.Date).encode()).hexdigest(), prefix + ": fit date hash")
    a.require(fit["class_counts"] == counts.tolist(), prefix + ": training counts")
    a.near(fit["class_weights"], len(train) / (2 * counts), prefix + ": class weights")
    a.require(fit["input_columns"] == x.columns.tolist(), prefix + ": input order")
    a.near(fit["imputer_statistics"], np.nanmedian(x.to_numpy(), axis=0), prefix + ": train-only medians")
    a.require(not any(w["category"] == "ConvergenceWarning" for w in fit["warnings"]), prefix + ": convergence")
    if task["model"] == "LR":
        z = x.to_numpy()
        if task["representation"] == "sensitivity":
            spline = SplineTransformer(n_knots=4, degree=3, knots="quantile", include_bias=False, extrapolation="constant")
            z = np.column_stack([spline.fit_transform(z[:, :1]), z[:, 1:]])
            a.near(fit["spline_knots_with_boundary_extensions"], spline.bsplines_[0].t, prefix + ": train-only spline knots")
        a.near(fit["scaler_mean"], z.mean(axis=0), prefix + ": train-only scaler mean")
        scale = z.std(axis=0)
        scale[scale == 0] = 1
        a.near(fit["scaler_scale"], scale, prefix + ": train-only scaler scale")
        a.require(max(fit["n_iter"]) < 5000, prefix + ": iteration cap")
    else:
        a.require(fit["boosted_rounds"] == 200, prefix + ": fixed boosting rounds")


def expected_tasks(assets):
    result = set()
    combinations = [("main", "L1", "M0"), ("main", "L1", "M1"), ("main", "L2", "M1"),
                    ("sensitivity", "L1", "M0"), ("sensitivity", "L1", "M1")]
    for asset in assets:
        for fold in range(1, 7):
            period = "development" if fold < 6 else "audit"
            for model in ("LR", "XGBoost"):
                for rep, label, input_set in combinations:
                    result.add((asset, period, fold, label, model, rep, input_set))
            result.add((asset, period, fold, "L2", "Constant", "main", "M0"))
    return result


def verify_training(run, assets, audit, plan):
    a = audit
    freeze = read_json(HERE / "freeze_manifest.json")
    for section in ["source_files", "data_and_audit_files"]:
        for name, item in freeze[section].items():
            p = HERE / name
            a.require(p.stat().st_size == item["bytes"] and digest(p) == item["sha256"], "Frozen file: " + name)
    manifest = read_json(run / "run_manifest.json")
    identity = manifest["identity"]
    a.require(identity["engine_sha256"] == digest(HERE / "run_experiment.py"), "Launched engine hash")
    a.require(identity["freeze_manifest_sha256"] == digest(HERE / "freeze_manifest.json"), "Launched freeze manifest")
    a.require(identity["protocol_sha256"] == digest(HERE / "protocol.json"), "Launched protocol")
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    a.require(fingerprint == manifest["run_fingerprint"], "Run fingerprint calculation")
    summary = read_json(run / "run_summary.json")
    a.require(summary["assets"] == assets, "Requested assets match collected run")
    a.require(summary["all_predictions_sha256"] == digest(run / "all_predictions.csv"), "Combined prediction hash")
    a.require(summary["context_predictions_sha256"] == digest(run / "context_predictions.csv"), "Context prediction hash")
    frames = {asset: read_csv(HERE / "newdata/model_inputs" / f"{asset}.csv") for asset in assets}
    splits = {asset: independent_splits(frame, plan) for asset, frame in frames.items()}
    descriptors, combined = set(), []
    tuned = constant = replayed = fits = 0
    for path in sorted((run / "tasks").glob("*/metadata.json")):
        meta = read_json(path)
        task = meta["task"]
        if task["asset"] not in assets:
            continue
        descriptor = tuple(task[k] for k in ["asset", "period", "fold", "label", "model", "representation", "input"])
        a.require(descriptor not in descriptors, "Unique task: " + path.parent.name)
        descriptors.add(descriptor)
        prefix = path.parent.name
        a.require(meta["complete"] and meta["run_fingerprint"] == fingerprint, prefix + ": complete same run")
        a.require(meta["input_sha256"] == digest(HERE / meta["input_file"]), prefix + ": model input hash")
        a.require(meta["predictions_sha256"] == digest(path.parent / "predictions.csv"), prefix + ": prediction hash")
        frame = frames[task["asset"]]
        tr, te, inner = splits[task["asset"]][task["period"], task["fold"]]
        verify_split(a, frame, tr, te, meta["split_record"], prefix)
        a.require(len(meta["inner_split_records"]) == 3, prefix + ": inner count")
        for k, ((itr, ite), record) in enumerate(zip(inner, meta["inner_split_records"])):
            verify_split(a, frame, itr, ite, record, prefix + f"/inner{k}")
        pred = read_csv(path.parent / "predictions.csv")
        expected_test = frame.iloc[te]
        a.require(pred.Date.tolist() == expected_test.Date.tolist(), prefix + ": exact dates")
        a.require(np.array_equal(pred.Actual.to_numpy(), expected_test["Label" + task["label"]].to_numpy()), prefix + ": labels")
        a.require(np.isfinite(pred.Probability).all() and pred.Probability.between(0, 1).all(), prefix + ": finite probabilities")
        a.require(np.array_equal(pred.Prediction.to_numpy(), (pred.Probability >= .5).astype(int).to_numpy()), prefix + ": threshold")
        a.require(meta["threshold"] == .5 and meta["prediction_rows"] == len(te), prefix + ": recorded settings")
        for output_name, task_name in zip(KEYS[:7], ["asset", "period", "fold", "label", "model", "representation", "input"]):
            a.require(pred[output_name].eq(task[task_name]).all(), prefix + ": prediction identity " + output_name)
        if task["model"] == "Constant":
            constant += 1
            a.require(meta["fit_count"] == 0 and np.all(pred.Probability == .5) and np.all(pred.Prediction == 1), prefix + ": exact constant")
            for model in ["LR", "XGBoost"]:
                combined.append(pred.assign(Model=model))
            continue
        tuned += 1
        fits += meta["fit_count"]
        a.require(meta["fit_count"] == 13, prefix + ": 12 inner fits plus refit")
        candidates = meta["candidates"]
        a.require(len(candidates) == 4, prefix + ": equal candidate budget")
        means = []
        for k, candidate in enumerate(candidates):
            a.require(candidate["index"] == k and candidate["parameters"] == plan["training"][task["model"]]["candidates"][k], prefix + ": frozen candidate")
            a.require(len(candidate["fold_scores"]) == 3 and len(candidate["fit_records"]) == 3, prefix + ": three validation folds")
            a.require(all(0 <= score <= 1 for score in candidate["fold_scores"]), prefix + ": valid tuning score")
            mean = float(np.mean(candidate["fold_scores"]))
            a.near(candidate["mean_score"], mean, prefix + ": mean tuning BA")
            means.append(mean)
            for (itr, _), record in zip(inner, candidate["fit_records"]):
                verify_fit_record(a, frame, task, itr, record, prefix + f"/candidate{k}")
        selected = next(k for k, mean in enumerate(means) if mean >= max(means) - 1e-12)
        a.require(meta["selected_candidate_index"] == selected and meta["selected_parameters"] == candidates[selected]["parameters"], prefix + ": train-only candidate selection")
        verify_fit_record(a, frame, task, tr, meta["final_fit"], prefix + "/refit")
        a.require(meta["model_sha256"] == digest(path.parent / "model.joblib"), prefix + ": model hash")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            estimator = joblib.load(path.parent / "model.joblib")
            replay = estimator.predict_proba(matrix(expected_test, task))[:, 1]
        a.near(replay, pred.Probability.to_numpy(), prefix + ": independent saved-estimator replay", tol=0)
        a.require(np.array_equal(estimator.classes_, [0, 1]), prefix + ": fitted classes")
        params = estimator.named_steps["estimator"].get_params()
        for key, expected in {**plan["training"][task["model"]]["fixed"], **meta["selected_parameters"]}.items():
            a.require(params[key] == expected, prefix + ": estimator parameter " + key)
        if task["model"] == "LR":
            a.require(params["class_weight"] == "balanced", prefix + ": LR balanced weighting")
        replayed += 1
        combined.append(pred)
    a.require(descriptors == expected_tasks(assets), "Complete predefined task matrix")
    a.require(tuned == 60 * len(assets) and constant == 6 * len(assets) and fits == 780 * len(assets), "Exact total fits")
    ledger = read_csv(run / "all_predictions.csv").sort_values(KEYS).reset_index(drop=True)
    rebuilt = pd.concat(combined, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    a.require(ledger.equals(rebuilt), "Combined ledger exactly reconstructs task predictions")
    a.require(not ledger.duplicated(KEYS).any() and len(ledger) == len(assets) * 1656 * 12, "Combined ledger coverage and uniqueness")
    context = read_csv(run / "context_predictions.csv")
    a.require(len(context) == len(assets) * 1656 * 3 and not context.duplicated(KEYS).any(), "Context coverage")
    for (asset, period, fold, label, model), cell in context.groupby(["Asset", "Period", "Fold", "Label", "Model"]):
        frame = frames[asset]
        tr, te, _ = splits[asset][period, fold]
        test = frame.iloc[te]
        cell = cell.sort_values("Date")
        a.require(cell.Date.tolist() == test.Date.tolist() and np.array_equal(cell.Actual, test["Label"+label]), "Context exact dates/labels")
        if model == "TrainingMajority":
            y = frame.iloc[tr]["Label" + label]
            target = np.full(len(te), int(y.sum() >= len(y) - y.sum()))
        else:
            a.require(model == "KnownComponentRule" and label == "L1", "Context rule identity")
            target = (test.S > 0).to_numpy(int)
        a.require(np.array_equal(cell.Prediction, target), "Context independent rule")
    return ledger, dict(tuned_tasks=tuned, constant_tasks=constant, fit_count=fits,
                        replayed_estimators=replayed, prediction_rows=len(ledger))


def direct_ba(y, prediction):
    return .5 * (np.mean(prediction[y == 0] == 0) + np.mean(prediction[y == 1] == 1))


def verify_statistics(run, stats, ledger, a, sample):
    metadata = read_json(stats / "metadata.json")
    a.require(metadata["complete"], "Statistics complete")
    a.require(metadata["statistics_code_sha256"] == digest(HERE / "summarize_experiment.py"), "Statistics source hash")
    a.require(metadata["predictions_sha256"] == digest(run / "all_predictions.csv"), "Statistics prediction source")
    a.require(metadata["protocol_sha256"] == digest(HERE / "protocol.json"), "Statistics frozen protocol")
    for name, record in metadata["output_files"].items():
        a.require(digest(stats / name) == record["sha256"] and (stats / name).stat().st_size == record["bytes"], "Statistics file integrity: " + name)
    cells = {}
    metrics = {}
    score_keys = ["Asset", "Period", "Representation", "Model", "Label", "Input"]
    for key, cell in ledger.groupby(score_keys):
        cell = cell.sort_values("Date")
        y, pred, score = cell.Actual.to_numpy(int), cell.Prediction.to_numpy(int), cell.Probability.to_numpy(float)
        cells[key] = (y, pred, score, cell.Date.to_numpy(), cell.Fold.to_numpy())
        metrics[key] = dict(BalancedAccuracy=direct_ba(y, pred), Accuracy=float(np.mean(y == pred)),
                           MacroF1=f1_score(y, pred, average="macro", zero_division=0),
                           ROCAUC=roc_auc_score(y, score), ActualPositiveShare=y.mean(),
                           PredictedPositiveShare=pred.mean())
    scores = read_csv(stats / "asset_scores.csv")
    a.require(len(scores) == 600 and not scores.duplicated(score_keys).any(), "600 independent metric cells")
    for row in scores.to_dict("records"):
        key = tuple(row[k] for k in score_keys)
        y, _, _, dates, _ = cells[key]
        a.require(row["Rows"] == len(y) and row["StartDate"] == dates[0] and row["EndDate"] == dates[-1], "Metric cell period bounds")
        for name, value in metrics[key].items():
            a.near(row[name], value, "Independent per-stock metric: " + name)
    sets = {"all25": sample["all_assets"], "original3": sample["original_assets"], "additional22": sample["expansion_assets"]}
    aggregate_scores = read_csv(stats / "aggregate_scores.csv")
    a.require(len(aggregate_scores) == 72, "72 aggregate metric cells")
    for row in aggregate_scores.to_dict("records"):
        group = sets[row["ReportingSet"]]
        for name in next(iter(metrics.values())):
            expected = np.mean([metrics[(asset, *(row[k] for k in score_keys[1:]))][name] for asset in group])
            a.near(row[name], expected, "Independent equal-stock metric mean")
        a.require(row["StockCount"] == len(group), "Aggregate metric group size")
    aggregate_effects = read_csv(stats / "aggregate_effects.csv")
    asset_effects = read_csv(stats / "asset_effects.csv")
    a.require(len(aggregate_effects) == 144 and len(asset_effects) == 1200, "Fixed effect-table dimensions")
    columns = ["Representation", "Model", "Label", "Effect"]
    cached = {}
    for record in metadata["bootstrap_metadata"]:
        period, block = record["period"], record["block_length"]
        index_file = stats / record["indices_file"]
        effects_file = stats / record["effects_file"]
        a.require(digest(index_file) == record["indices_sha256"] and digest(effects_file) == record["effects_sha256"], "Bootstrap artifact hashes")
        with np.load(index_file) as z:
            indices, dates, folds, assets, labels = [z[k] for k in ["indices", "dates", "folds", "assets", "labels"]]
        with np.load(effects_file) as z:
            draws, points, effect_keys = [z[k] for k in ["effects", "points", "effect_keys"]]
            a.require(np.array_equal(z["assets"], assets), "Bootstrap effects use same asset order")
        a.require(assets.tolist() == sample["all_assets"] and labels.tolist() == ["L1", "L2"], "Joint bootstrap assets/labels")
        count = 2000 if block == 20 else 1000
        a.require(block in [10, 20, 40] and len(indices) == count and draws.shape == (count, 25, 8), "Fixed bootstrap dimensions")
        a.require(record["requested_replicates"] == count and record["retained_replicates"] == count, "Full retained replicate count")
        reference = cells[(assets[0], period, "main", "LR", "L1", "M0")]
        a.require(np.array_equal(dates, reference[3]) and np.array_equal(folds, reference[4]), "Bootstrap date and fold order")
        joint = np.column_stack([cells[(asset, period, "main", "LR", label, "M0")][0]
                                 for asset in assets for label in labels])
        seed = int.from_bytes(hashlib.sha256(json.dumps(["cross-industry-bootstrap-v1", 20261021, period, int(block)], separators=(",", ":")).encode()).digest()[:8], "little")
        a.require(seed == record["seed"], "Predefined shared bootstrap seed")
        # Independent sequential regeneration confirms both block construction and joint rejection.
        rng = np.random.default_rng(seed)
        starts_and_lengths = [(np.flatnonzero(folds == fold)[0], int(np.sum(folds == fold))) for fold in sorted(set(folds))]
        attempted = rejected = retained = 0
        while retained < count and attempted < count * 10:
            parts = []
            for start, length in starts_and_lengths:
                block_starts = rng.integers(0, length, size=(length + block - 1) // block)
                local = np.concatenate([(np.arange(block) + first) % length for first in block_starts])[:length]
                parts.append(local + start)
            candidate = np.concatenate(parts)
            attempted += 1
            sums = joint[candidate].sum(axis=0)
            if np.any(sums == 0) or np.any(sums == len(candidate)):
                rejected += 1
                continue
            a.require(np.array_equal(candidate, indices[retained]), "Exact paired bootstrap draw stream")
            retained += 1
        a.require(retained == count and attempted == record["attempted_draws"] and rejected == record["rejected_draws"], "Bootstrap attempts and rejection counts")
        def independently_compute(effect, asset, chosen=None):
            rep, model, label, kind = effect
            if kind == "label_contrast":
                return independently_compute((rep, model, "L1", "increment"), asset, chosen) - independently_compute((rep, model, "L2", "increment"), asset, chosen)
            y, p0 = cells[(asset, period, rep, model, label, "M0")][:2]
            p1 = cells[(asset, period, rep, model, label, "M1")][1]
            if chosen is not None:
                y, p0, p1 = y[chosen], p0[chosen], p1[chosen]
            return direct_ba(y, p1) - direct_ba(y, p0)
        for asset_index, asset in enumerate(assets):
            for effect_index, effect in enumerate(effect_keys):
                a.near(points[asset_index, effect_index], independently_compute(effect, asset), "Independent observed BA increment/contrast")
                for draw_index in [0, 1, count // 2, count - 2, count - 1]:
                    a.near(draws[draw_index, asset_index, effect_index], independently_compute(effect, asset, indices[draw_index]), "Direct metric recomputation of bootstrap draw")
        cached[period, block] = (assets.tolist(), [tuple(key) for key in effect_keys], points, draws)
    a.require(set(cached) == {(period, block) for period in ["development", "audit"] for block in [10, 20, 40]}, "All six bootstrap runs")
    for table, individual in [(asset_effects, True), (aggregate_effects, False)]:
        for row in table.to_dict("records"):
            assets, effect_keys, points, draws = cached[row["Period"], row["BlockLength"]]
            e = effect_keys.index(tuple(row[k] for k in columns))
            selected = [assets.index(row["Asset"])] if individual else [assets.index(s) for s in sets[row["ReportingSet"]]]
            point = float(points[selected].mean(axis=0)[e])
            distribution = draws[:, selected].mean(axis=1)[:, e]
            a.near(row["Estimate"], point, "Effect point estimate")
            a.near([row["CILower"], row["CIUpper"]], np.quantile(distribution, [.025, .975]), "Full-distribution percentile interval")
            a.require(row["Replicates"] == len(distribution) and row["StockCount"] == len(selected), "Effect sample/draw counts")
            if not individual and row["ReportingSet"] == "additional22":
                p = (1 + np.sum(np.abs(distribution - point) >= abs(point))) / (len(distribution) + 1)
                a.near(row["BootstrapP"], p, "Centered two-sided bootstrap p")
            else:
                a.require(pd.isna(row["BootstrapP"]) and pd.isna(row["HolmP"]) and row["HolmFamilySize"] == 0, "Descriptive summaries have no inferential p")
    for block in [10, 20, 40]:
        for rep, count in [("main", 12), ("sensitivity", 4)]:
            group = aggregate_effects.loc[(aggregate_effects.BlockLength == block) & (aggregate_effects.Representation == rep) & (aggregate_effects.ReportingSet == "additional22")]
            a.require(len(group) == count and group.HolmFamilySize.eq(count).all(), "Fixed Holm family across both periods")
            p = group.BootstrapP.to_numpy()
            corrected = np.empty(len(p))
            largest = 0.
            for rank, index in enumerate(np.argsort(p, kind="stable")):
                largest = max(largest, p[index] * (count - rank))
                corrected[index] = min(largest, 1.)
            a.near(group.HolmP.to_numpy(), corrected, "Independent Holm adjustment")
            a.require(np.array_equal(group.SignificantHolm05.to_numpy(), corrected < .05), "Holm significance flags")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assets", nargs="+")
    parser.add_argument("--stats", type=Path)
    args = parser.parse_args()
    sample = read_json(HERE / "sample_manifest.json")
    assets = args.assets or sample["all_assets"]
    a = Audit()
    report = dict(assets=assets, passed=False, stats_validated=False, source_sha256=digest(Path(__file__)))
    try:
        ledger, counts = verify_training(args.run, assets, a, read_json(HERE / "protocol.json"))
        report.update(counts)
        if args.stats:
            verify_statistics(args.run, args.stats, ledger, a, sample)
            report["stats_validated"] = True
        report["passed"] = True
    except Exception as error:
        if not a.failures:
            a.failures.append(f"{type(error).__name__}: {error}")
    report.update(checks=a.checks, failures=a.failures, completed_utc=datetime.now(timezone.utc).isoformat())
    path = args.output or args.run / "independent_experiment_validation.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
