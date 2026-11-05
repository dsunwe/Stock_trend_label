#!/usr/bin/env python3
"""Frozen-protocol paired inference for the 25-stock extension.

No model is refitted or selected here. Confidence intervals condition on the
selected stocks and saved fitted predictions. All stocks share each bootstrap
date resample; undefined class-balanced statistics invalidate the whole draw.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PERIODS = ("development", "audit")
LABELS = ("L1", "L2")
MODELS = ("LR", "XGBoost")
CELL_KEYS = ("Representation", "Model", "Label", "Input")
EFFECT_KEYS = ("Representation", "Model", "Label", "Effect")
CELLS = tuple((rep, model, label, inp)
              for rep, labels in (("main", LABELS), ("sensitivity", ("L1",)))
              for model in MODELS for label in labels for inp in ("M0", "M1"))
INCREMENTS = tuple((rep, model, label, "increment")
                   for rep, labels in (("main", LABELS), ("sensitivity", ("L1",)))
                   for model in MODELS for label in labels)
EFFECTS = INCREMENTS + tuple(("main", model, "L1_minus_L2", "label_contrast") for model in MODELS)
PRED_KEYS = ("Asset", "Period", *CELL_KEYS, "Date")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def stable_seed(period: str, block: int, base: int = 20261021) -> int:
    encoded = json.dumps(["cross-industry-bootstrap-v1", base, period, int(block)], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")


def verify_frozen_inputs() -> tuple[dict, dict, dict[str, pd.DataFrame]]:
    freeze = json.loads((HERE / "freeze_manifest.json").read_text())
    protocol = json.loads((HERE / "protocol.json").read_text())
    sample = json.loads((HERE / "sample_manifest.json").read_text())
    for filename in ("protocol.json", "sample_manifest.json"):
        if sha256(HERE / filename) != freeze["source_files"][filename]["sha256"]:
            raise ValueError(f"Frozen design file changed: {filename}")
    inputs = {}
    for asset in sample["all_assets"]:
        name = f"newdata/model_inputs/{asset}.csv"
        if sha256(HERE / name) != freeze["data_and_audit_files"][name]["sha256"]:
            raise ValueError(f"Frozen model input changed: {asset}")
        inputs[asset] = pd.read_csv(HERE / name, float_precision="round_trip")
    return protocol, sample, inputs


def expected_calendar(frame: pd.DataFrame, protocol: dict, period: str) -> pd.DataFrame:
    if period == "development":
        pieces = []
        for fold in protocol["calendar_design"]["outer_folds"]:
            current = frame.loc[frame.Date.between(fold["test_start"], fold["test_end"])].copy()
            if len(current) != fold["test_rows"]:
                raise ValueError("Frozen input does not match expected fold length")
            current["Fold"] = fold["fold"]
            pieces.append(current)
        return pd.concat(pieces, ignore_index=True)
    start, end = protocol["calendar_design"]["retrospective_audit_origins"]
    current = frame.loc[frame.Date.between(start, end)].copy()
    current["Fold"] = 6
    if len(current) != protocol["calendar_design"]["retrospective_audit_expected_rows"]:
        raise ValueError("Frozen input does not match audit length")
    return current.reset_index(drop=True)


def load_predictions(path: Path, protocol: dict, sample: dict,
                     inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    required = [*PRED_KEYS, "Fold", "Actual", "Probability", "Prediction"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"Prediction columns must include {required}")
    if frame[required].isna().any().any() or frame.duplicated(list(PRED_KEYS)).any():
        raise ValueError("Missing or duplicate predictions")
    if set(frame.Asset) != set(sample["all_assets"]) or set(frame.Period) != set(PERIODS):
        raise ValueError("All 25 stocks and both periods are required; partial inference is forbidden")
    if not frame.Actual.isin([0, 1]).all() or not frame.Prediction.isin([0, 1]).all():
        raise ValueError("Actual and Prediction must be binary")
    probability = frame.Probability.to_numpy(dtype=float)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Prediction probabilities must be finite and bounded")
    if not np.array_equal((probability >= protocol["training"]["threshold"]).astype(int), frame.Prediction):
        raise ValueError("Prediction threshold is inconsistent")
    frame = frame.sort_values(list(PRED_KEYS)).reset_index(drop=True)
    grouped = frame.groupby(["Asset", "Period", *CELL_KEYS], sort=False)
    expected_groups = len(sample["all_assets"]) * len(PERIODS) * len(CELLS)
    if len(grouped) != expected_groups:
        raise ValueError(f"Expected {expected_groups} complete metric cells, got {len(grouped)}")
    common_calendars = {}
    for asset in sample["all_assets"]:
        for period in PERIODS:
            expected = expected_calendar(inputs[asset], protocol, period)
            calendar = expected[["Date", "Fold"]].reset_index(drop=True)
            if period in common_calendars and not calendar.equals(common_calendars[period]):
                raise ValueError("Evaluation calendars differ between assets")
            common_calendars[period] = calendar
            for rep, model, label, inp in CELLS:
                key = (asset, period, rep, model, label, inp)
                if key not in grouped.groups:
                    raise ValueError(f"Missing prediction cell: {key}")
                cell = grouped.get_group(key).sort_values("Date").reset_index(drop=True)
                if not cell[["Date", "Fold"]].equals(calendar):
                    raise ValueError(f"Unexpected dates or folds: {key}")
                y = expected[f"Label{label}"]
                if not np.array_equal(cell.Actual, y):
                    raise ValueError(f"Predicted ledger outcomes disagree with frozen labels: {key}")
                for _, fold_group in cell.groupby("Fold"):
                    if fold_group.Actual.nunique() != 2:
                        raise ValueError(f"One-class evaluation fold: {key}")
                if rep == "main" and label == "L2" and inp == "M0":
                    if not cell.Probability.eq(.5).all() or not cell.Prediction.eq(1).all():
                        raise ValueError("L2 M0 is not the fixed balanced constant comparator")
    return frame


def point_metrics(y: np.ndarray, prediction: np.ndarray, score: np.ndarray) -> dict[str, float]:
    if np.unique(y).size != 2:
        raise ValueError("Balanced Accuracy requires both classes in this protocol")
    return {
        "BalancedAccuracy": float(balanced_accuracy_score(y, prediction)),
        "Accuracy": float(accuracy_score(y, prediction)),
        "MacroF1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "ROCAUC": float(roc_auc_score(y, score)),
        "ActualPositiveShare": float(y.mean()),
        "PredictedPositiveShare": float(prediction.mean()),
    }


def asset_point_scores(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, cell in frame.groupby(["Asset", "Period", *CELL_KEYS], sort=False):
        cell = cell.sort_values("Date")
        rows.append({**dict(zip(("Asset", "Period", *CELL_KEYS), key)),
                     "Rows": len(cell), "StartDate": cell.Date.iloc[0], "EndDate": cell.Date.iloc[-1],
                     **point_metrics(cell.Actual.to_numpy(), cell.Prediction.to_numpy(), cell.Probability.to_numpy())})
    return pd.DataFrame(rows)


def reporting_sets(sample: dict) -> dict[str, list[str]]:
    return {"all25": sample["all_assets"], "original3": sample["original_assets"],
            "additional22": sample["expansion_assets"]}


def aggregate_point_scores(scores: pd.DataFrame, sample: dict) -> pd.DataFrame:
    columns = ["BalancedAccuracy", "Accuracy", "MacroF1", "ROCAUC", "ActualPositiveShare", "PredictedPositiveShare"]
    rows = []
    for group_name, assets in reporting_sets(sample).items():
        for key, group in scores.loc[scores.Asset.isin(assets)].groupby(["Period", *CELL_KEYS], sort=False):
            if len(group) != len(assets) or group.Rows.nunique() != 1:
                raise ValueError("Incomplete asset metric aggregation")
            rows.append({"ReportingSet": group_name, "StockCount": len(assets),
                         **dict(zip(("Period", *CELL_KEYS), key)), "Rows": int(group.Rows.iloc[0]),
                         "StartDate": group.StartDate.min(), "EndDate": group.EndDate.max(),
                         **{column: float(group[column].mean()) for column in columns}})
    return pd.DataFrame(rows)


def paired_draw_indices(folds: np.ndarray, outcomes: np.ndarray, block_length: int,
                        replicates: int, seed: int, attempt_multiplier: int = 10) -> tuple[np.ndarray, dict]:
    """Candidate-major, fold-minor circular blocks with whole-draw rejection.

    outcomes has shape [dates, all asset-label cells]. A candidate is rejected
    if ANY cell lacks one class. The same accepted indices serve every result.
    """
    folds = np.asarray(folds)
    outcomes = np.asarray(outcomes, dtype=np.int8)
    if outcomes.ndim != 2 or len(outcomes) != len(folds) or not np.isin(outcomes, [0, 1]).all():
        raise ValueError("Malformed joint label array")
    if min(block_length, replicates, attempt_multiplier) < 1:
        raise ValueError("Positive bootstrap settings are required")
    segments = [np.flatnonzero(folds == fold) for fold in np.unique(folds)]
    if any(np.any(np.diff(indices) != 1) for indices in segments):
        raise ValueError("Each fold must be a contiguous evaluation-date interval")
    if not np.array_equal(np.concatenate(segments), np.arange(len(folds))):
        raise ValueError("Folds must appear in chronological increasing order")
    rng = np.random.default_rng(seed)
    indices_out = np.empty((replicates, len(folds)), dtype=np.uint16 if len(folds) < 65536 else np.uint32)
    retained = attempted = rejected = 0
    while retained < replicates and attempted < attempt_multiplier * replicates:
        parts = []
        for positions in segments:
            n = len(positions)
            starts = rng.integers(0, n, size=int(np.ceil(n / block_length)))
            local = ((starts[:, None] + np.arange(block_length)) % n).ravel()[:n]
            parts.append(positions[local])
        indices = np.concatenate(parts)
        attempted += 1
        positives = outcomes[indices].sum(axis=0)
        if np.any((positives == 0) | (positives == len(indices))):
            rejected += 1
            continue
        indices_out[retained] = indices
        retained += 1
    metadata = {"seed": int(seed), "block_length": int(block_length), "requested_replicates": replicates,
                "attempted_draws": attempted, "rejected_draws": rejected, "retained_replicates": retained,
                "attempt_cap": attempt_multiplier * replicates, "dates": len(folds),
                "joint_label_cells": outcomes.shape[1], "segment_sizes": [len(x) for x in segments]}
    if retained != replicates:
        raise RuntimeError(f"Insufficient valid joint bootstrap draws: {metadata}")
    return indices_out, metadata


def indices_to_weights(indices: np.ndarray, n_dates: int) -> np.ndarray:
    if indices.ndim != 2 or np.any(indices >= n_dates) or np.any(indices < 0):
        raise ValueError("Invalid resampled date indices")
    weights = np.zeros((len(indices), n_dates), dtype=np.float64)
    np.add.at(weights, (np.arange(len(indices))[:, None], indices), 1)
    return weights


def paired_ba_increment(y: np.ndarray, prediction0: np.ndarray, prediction1: np.ndarray,
                        weights: np.ndarray) -> np.ndarray:
    """Exact change in resampled BA, allowing all paired series as columns."""
    y = np.asarray(y, dtype=float)
    prediction0 = np.asarray(prediction0)
    prediction1 = np.asarray(prediction1)
    if y.shape != prediction0.shape or y.shape != prediction1.shape:
        raise ValueError("Paired outcomes and predictions differ in shape")
    if y.ndim == 1:
        y = y[:, None]
        prediction0 = prediction0[:, None]
        prediction1 = prediction1[:, None]
    positive = weights @ y
    negative = weights.sum(axis=1)[:, None] - positive
    if np.any((positive == 0) | (negative == 0)):
        raise ValueError("One-class bootstrap draw must be rejected jointly")
    difference = prediction1.astype(float) - prediction0.astype(float)
    positive_change = weights @ (difference * y)
    negative_change = weights @ (-difference * (1 - y))
    return .5 * (positive_change / positive + negative_change / negative)


def inference(point: float, distribution: np.ndarray, include_p: bool = True) -> dict[str, float | int]:
    distribution = np.asarray(distribution, dtype=float)
    if distribution.ndim != 1 or not len(distribution) or not np.isfinite(distribution).all():
        raise ValueError("Every retained bootstrap contrast must be finite")
    if not np.isfinite(point):
        raise ValueError("Observed contrast must be finite")
    return {"Estimate": float(point), "CILower": float(np.quantile(distribution, .025)),
            "CIUpper": float(np.quantile(distribution, .975)), "Replicates": len(distribution),
            "BootstrapP": float((1 + np.sum(np.abs(distribution - point) >= abs(point))) / (len(distribution) + 1)) if include_p else np.nan}


def holm(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid Holm input")
    order = np.argsort(p, kind="stable")
    result = np.empty(len(p), dtype=float)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def apply_holm(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["HolmP"] = np.nan
    out["HolmFamilySize"] = 0
    out["SignificantHolm05"] = False
    out["InferenceRole"] = "descriptive companion"
    for block in sorted(out.BlockLength.unique()):
        for rep, count in (("main", 12), ("sensitivity", 4)):
            mask = out.ReportingSet.eq("additional22") & out.BlockLength.eq(block) & out.Representation.eq(rep)
            group = out.loc[mask]
            if len(group) != count:
                raise ValueError(f"Incomplete Holm family: block={block}, representation={rep}, n={len(group)}")
            adjusted = holm(group.BootstrapP.to_numpy())
            out.loc[mask, "HolmP"] = adjusted
            out.loc[mask, "HolmFamilySize"] = count
            out.loc[mask, "SignificantHolm05"] = adjusted < .05
            out.loc[mask, "InferenceRole"] = "main fixed-sample tests" if rep == "main" else "secondary sensitivity tests"
    return out


def period_arrays(frame: pd.DataFrame, sample: dict, period: str):
    selected = frame.loc[frame.Period.eq(period)]
    groups = selected.groupby(["Asset", *CELL_KEYS], sort=False)
    assets = sample["all_assets"]
    ref = groups.get_group((assets[0], *CELLS[0])).sort_values("Date")
    joint = np.empty((len(ref), len(assets), len(LABELS)), dtype=np.int8)
    ys, pred0, pred1 = [], [], []
    for a, asset in enumerate(assets):
        for l, label in enumerate(LABELS):
            cell = groups.get_group((asset, "main", "LR", label, "M0")).sort_values("Date")
            joint[:, a, l] = cell.Actual.to_numpy(dtype=np.int8)
        for rep, model, label, _ in INCREMENTS:
            m0 = groups.get_group((asset, rep, model, label, "M0")).sort_values("Date")
            m1 = groups.get_group((asset, rep, model, label, "M1")).sort_values("Date")
            ys.append(m0.Actual.to_numpy(dtype=np.int8))
            pred0.append(m0.Prediction.to_numpy(dtype=np.int8))
            pred1.append(m1.Prediction.to_numpy(dtype=np.int8))
    return (ref.Date.to_numpy(), ref.Fold.to_numpy(dtype=int), joint.reshape(len(ref), -1),
            np.stack(ys, axis=1), np.stack(pred0, axis=1), np.stack(pred1, axis=1))


def with_label_contrasts(increments: np.ndarray) -> np.ndarray:
    """Last dimension has the six INCREMENTS; append two paired differences."""
    if increments.shape[-1] != len(INCREMENTS):
        raise ValueError("Expected all six incremental comparisons")
    contrasts = []
    for model in MODELS:
        first = INCREMENTS.index(("main", model, "L1", "increment"))
        second = INCREMENTS.index(("main", model, "L2", "increment"))
        contrasts.append(increments[..., first] - increments[..., second])
    return np.concatenate([increments, np.stack(contrasts, axis=-1)], axis=-1)


def context_scores(path: Path, protocol: dict, sample: dict,
                   inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not path.exists():
        raise ValueError("Contextual baseline ledger is required")
    frame = pd.read_csv(path, float_precision="round_trip")
    rows = []
    required = ["Asset", "Period", "Label", "Model", "Date", "Actual", "Prediction", "Probability", "Fold"]
    if not set(required).issubset(frame.columns) or frame[required].isna().any().any():
        raise ValueError("Incomplete contextual predictions")
    keys = ["Asset", "Period", "Label", "Model"]
    if frame.duplicated([*keys, "Date"]).any():
        raise ValueError("Duplicate contextual baseline rows")
    expected_keys = {(asset, period, label, model)
                     for asset in sample["all_assets"] for period in PERIODS
                     for label, model in (("L1", "KnownComponentRule"), ("L1", "TrainingMajority"), ("L2", "TrainingMajority"))}
    if set(frame[keys].itertuples(index=False, name=None)) != expected_keys:
        raise ValueError("All 150 predefined contextual baseline cells are required")
    for key, cell in frame.groupby(keys, sort=False):
        asset, period, label, model = key
        if asset not in inputs or period not in PERIODS or label not in LABELS:
            raise ValueError("Unexpected contextual key")
        expected = expected_calendar(inputs[asset], protocol, period)
        cell = cell.sort_values("Date").reset_index(drop=True)
        if not cell[["Date", "Fold"]].equals(expected[["Date", "Fold"]]):
            raise ValueError("Contextual dates do not align")
        if not np.array_equal(cell.Actual, expected[f"Label{label}"]):
            raise ValueError("Contextual labels do not align")
        if not cell.Prediction.isin([0, 1]).all() or not np.isfinite(cell.Probability).all():
            raise ValueError("Malformed contextual predictions")
        if not np.array_equal(cell.Probability, cell.Prediction):
            raise ValueError("Context scores must equal deterministic predicted classes")
        if model == "KnownComponentRule":
            predicted = expected.S.gt(0).to_numpy(dtype=int)
        else:
            predicted = np.empty(len(expected), dtype=int)
            for fold in expected.Fold.unique():
                if fold == 6:
                    start, end = protocol["calendar_design"]["development_origins"]
                else:
                    fold_info = next(f for f in protocol["calendar_design"]["outer_folds"] if f["fold"] == fold)
                    start, end = fold_info["train_start"], fold_info["train_end"]
                training = inputs[asset].loc[inputs[asset].Date.between(start, end), f"Label{label}"]
                majority = int(training.sum() >= len(training) / 2)
                predicted[expected.Fold.eq(fold)] = majority
        if not np.array_equal(cell.Prediction, predicted):
            raise ValueError(f"Context baseline disagrees with frozen rule: {key}")
        rows.append({**dict(zip(keys, key)), "Rows": len(cell),
                     "StartDate": cell.Date.iloc[0], "EndDate": cell.Date.iloc[-1],
                     **point_metrics(cell.Actual.to_numpy(), cell.Prediction.to_numpy(), cell.Probability.to_numpy())})
    return pd.DataFrame(rows)


def analyse(run: Path, output: Path) -> dict:
    protocol, sample, inputs = verify_frozen_inputs()
    run_summary = json.loads((run / "run_summary.json").read_text())
    if run_summary.get("complete_all_25") is not True:
        raise ValueError("Inference requires the completed all-25 experiment")
    prediction_path = run / "all_predictions.csv"
    context_path = run / "context_predictions.csv"
    for path, field in ((prediction_path, "all_predictions_sha256"), (context_path, "context_predictions_sha256")):
        if sha256(path) != run_summary[field]:
            raise ValueError(f"Training ledger hash changed: {path.name}")
    frame = load_predictions(prediction_path, protocol, sample, inputs)
    output.mkdir(parents=True, exist_ok=True)
    scores = asset_point_scores(frame)
    scores.to_csv(output / "asset_scores.csv", index=False)
    aggregate_point_scores(scores, sample).to_csv(output / "aggregate_scores.csv", index=False)
    contexts = context_scores(context_path, protocol, sample, inputs)
    contexts.to_csv(output / "context_scores.csv", index=False)
    statistics = protocol["statistics"]
    settings = [(statistics["primary_block_length"], statistics["primary_replicates"])] + [
        (block, statistics["sensitivity_replicates"]) for block in statistics["sensitivity_block_lengths"]]
    aggregate_rows, asset_rows, bootstrap_records = [], [], []
    for period in PERIODS:
        dates, folds, joint, y, p0, p1 = period_arrays(frame, sample, period)
        # The one-row unit-weight matrix recovers ordinary paired BA exactly.
        point = paired_ba_increment(y, p0, p1, np.ones((1, len(dates)))).reshape(25, len(INCREMENTS))
        point = with_label_contrasts(point)
        for block, count in settings:
            seed = stable_seed(period, block, statistics["bootstrap_seed_base"])
            indices, info = paired_draw_indices(folds, joint, block, count, seed)
            weights = indices_to_weights(indices, len(dates))
            with threadpool_limits(limits=1):
                increment_draws = paired_ba_increment(y, p0, p1, weights).reshape(count, 25, len(INCREMENTS))
            draws = with_label_contrasts(increment_draws)
            indices_path = output / f"draw_indices_{period}_block{block}.npz"
            effects_path = output / f"bootstrap_effects_{period}_block{block}.npz"
            np.savez_compressed(indices_path, indices=indices, dates=dates.astype(str), folds=folds,
                                assets=np.asarray(sample["all_assets"]), labels=np.asarray(LABELS))
            np.savez_compressed(effects_path, effects=draws, points=point,
                                assets=np.asarray(sample["all_assets"]), effect_keys=np.asarray(EFFECTS))
            info.update({"period": period, "indices_file": indices_path.name, "indices_sha256": sha256(indices_path),
                         "effects_file": effects_path.name, "effects_sha256": sha256(effects_path)})
            bootstrap_records.append(info)
            for a, asset in enumerate(sample["all_assets"]):
                for e, effect in enumerate(EFFECTS):
                    asset_rows.append({"Asset": asset, "Period": period, "StockCount": 1,
                                       **dict(zip(EFFECT_KEYS, effect)), "BlockLength": block,
                                       **inference(point[a, e], draws[:, a, e], include_p=False),
                                       "HolmP": np.nan, "HolmFamilySize": 0, "SignificantHolm05": False,
                                       "InferenceRole": "descriptive heterogeneity"})
            for group_name, assets in reporting_sets(sample).items():
                positions = [sample["all_assets"].index(asset) for asset in assets]
                group_point = point[positions].mean(axis=0)
                group_draws = draws[:, positions].mean(axis=1)
                for e, effect in enumerate(EFFECTS):
                    aggregate_rows.append({"ReportingSet": group_name, "Period": period,
                                           "StockCount": len(positions), **dict(zip(EFFECT_KEYS, effect)),
                                           "BlockLength": block,
                                           **inference(group_point[e], group_draws[:, e], include_p=group_name == "additional22")})
            print(json.dumps({"period": period, "block": block, "replicates": count,
                              "attempted": info["attempted_draws"], "rejected": info["rejected_draws"]}), flush=True)
    aggregates = apply_holm(pd.DataFrame(aggregate_rows))
    assets = pd.DataFrame(asset_rows)
    aggregates.to_csv(output / "aggregate_effects.csv", index=False)
    assets.to_csv(output / "asset_effects.csv", index=False)
    metadata = {"complete": True, "created_utc": datetime.now(timezone.utc).isoformat(),
                "protocol_sha256": sha256(HERE / "protocol.json"), "sample_sha256": sha256(HERE / "sample_manifest.json"),
                "freeze_manifest_sha256": sha256(HERE / "freeze_manifest.json"),
                "statistics_code_sha256": sha256(Path(__file__)),
                "training_run_summary_sha256": sha256(run / "run_summary.json"),
                "predictions_sha256": sha256(prediction_path), "context_predictions_sha256": sha256(context_path),
                "prediction_rows": len(frame), "metric_cells": len(scores), "aggregate_effect_rows": len(aggregates),
                "asset_effect_rows": len(assets), "context_cells": len(contexts),
                "bootstrap_metadata": bootstrap_records,
                "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__},
                "dimension_order": {"bootstrap_effects": ["replicate", "asset", "effect"],
                                    "draw_indices": ["replicate", "evaluation_date_position"],
                                    "effect_key_fields": list(EFFECT_KEYS)},
                "interpretation": {"metric_aggregation": "Compute per-asset BA, then average paired per-asset increments; no stock-day IID pooling",
                                   "intervals": "Pointwise 95% percentile; not simultaneous and not multiplicity-adjusted",
                                   "tests": "Approximate centered two-sided bootstrap; main additional22 Holm12 and secondary sensitivity Holm4, separately per block length",
                                   "scope": "Conditional on fixed stocks and fitted predictions; no model refit, population-of-stocks inference, causal interpretation, equivalence claim or trading-profit inference"},
                "output_files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(output.iterdir()) if p.is_file() and p.name != "metadata.json"}}
    write_json(output / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed engine directory containing all_predictions.csv")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new empty statistics output directory to preserve completed analyses")
    result = analyse(args.run, args.output)
    print(json.dumps({k: result[k] for k in ("complete", "prediction_rows", "metric_cells", "aggregate_effect_rows", "asset_effect_rows")}))


if __name__ == "__main__":
    main()
