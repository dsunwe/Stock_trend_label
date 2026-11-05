#!/usr/bin/env python3
"""Summarize the isolated post-hoc L2 S-control supplement, without fitting.

Real inference requires --execute-inference, a frozen protocol, and a complete
new 25-stock ledger. --synthetic-self-test uses only artificial arrays and does
not consume stock predictions, create results, or certify a completed experiment.

The audited original helper functions supply BA, percentile intervals, centered
bootstrap p-values and Holm arithmetic. Original main12/secondary4 outputs are
read-only. The only new family is supplemental8, separately at each block length.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from types import ModuleType

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PERIODS = ("development", "audit")
MODELS = ("LR", "XGBoost")
REPRESENTATION = "supplement_L2_S"
FAMILY = "posthoc_L2_S_supplement_8"
EFFECT_TYPES = ("L2_increment_S_control", "matched_input_L1_minus_L2")
CELL_KEYS = ("Representation", "Model", "Label", "Input")
PRED_KEYS = ("Asset", "Period", *CELL_KEYS, "Date")
EFFECT_FIELDS = ("Representation", "Model", "Label", "Effect")
EFFECT_KEYS = tuple((REPRESENTATION, m, "L2", EFFECT_TYPES[0]) for m in MODELS) + tuple(
    (REPRESENTATION, m, "L1_minus_L2", EFFECT_TYPES[1]) for m in MODELS)
HELPER_REL = "research/cross_industry/summarize_experiment.py"
HELPER_SHA256 = "c824d396676793a67e8957db60fe746cf41633e4c61e4de050b5b0fa5ced22b8"
DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / "protocol/supplement_protocol.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def safe_child(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f"Path escapes its root: {relative}")
    return path


def load_helpers(reference: Path):
    path = reference / HELPER_REL
    require(sha256(path) == HELPER_SHA256, "Original statistics helper source changed")
    # Compile in memory: an ordinary source loader may write __pycache__ into
    # the archived reference tree, which must remain unchanged.
    module = ModuleType("frozen_original_statistics_helpers")
    module.__file__ = str(path.resolve())
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def reporting_sets(protocol: dict) -> dict[str, list[str]]:
    sample = protocol["sample"]
    return {"all25": sample["all_assets"], "original3": sample["original_assets"],
            "additional22": sample["additional_assets"]}


def expected_tests() -> set[tuple[str, str, str]]:
    return {(effect, period, model) for effect in EFFECT_TYPES for period in PERIODS for model in MODELS}


def verify_context(protocol_path: Path, freeze_path: Path, reference: Path | None):
    protocol = read_json(protocol_path)
    freeze = read_json(freeze_path)
    root = freeze_path.resolve().parent
    require(freeze.get("protocol_frozen") is True, "Supplement protocol is not frozen")
    require(protocol.get("status", {}).get("protocol_frozen") is True, "Protocol remains a draft")
    require(safe_child(root, freeze["protocol_path"]) == protocol_path.resolve(), "Freeze/protocol path mismatch")
    require(sha256(protocol_path) == freeze["protocol_sha256"], "Supplement protocol hash mismatch")
    files = freeze["implementation_files"]
    own_relative = str(Path(__file__).resolve().relative_to(root))
    require(own_relative in files, "Statistics adapter is absent from frozen implementation files")
    for relative, record in files.items():
        path = safe_child(root, relative)
        require(sha256(path) == record["sha256"], f"Frozen implementation changed: {relative}")
        require(path.stat().st_size == record["bytes"], f"Frozen file size changed: {relative}")
    environment = freeze["environment"]
    require(platform.python_version() == environment["python"], "Python version differs from freeze")
    wanted_versions = dict(x.split("==", 1) for x in protocol["environment"]["requirements_exact"])
    require(environment["packages"] == wanted_versions, "Freeze/protocol environment mismatch")
    for name, wanted in wanted_versions.items():
        require(importlib.metadata.version(name) == wanted, f"Runtime version differs: {name}")
    reference = (reference or Path(protocol["reference_package"]["path"])).resolve()
    hashes = protocol["reference_package"]["source_fingerprints_sha256"]
    for relative, wanted in hashes.items():
        require(sha256(safe_child(reference, relative)) == wanted, f"Original reference changed: {relative}")
    helpers = load_helpers(reference)
    original_protocol, original_sample, inputs = helpers.verify_frozen_inputs()
    groups = reporting_sets(protocol)
    require(groups["all25"] == original_sample["all_assets"], "Fixed asset order changed")
    require(groups["original3"] == original_sample["original_assets"], "Original3 membership changed")
    require(groups["additional22"] == original_sample["expansion_assets"], "Additional22 membership changed")
    require([len(groups[k]) for k in ("all25", "original3", "additional22")] == [25, 3, 22], "Invalid reporting sets")
    stats = protocol["statistics"]
    require(stats["new_family_id"] == FAMILY and stats["new_family_size"] == 8, "Supplement family changed")
    declared = [(x["effect"], x["period"], x["model"]) for x in stats["tests"]]
    require(len(declared) == 8 and set(declared) == expected_tests(), "Supplement must declare exactly eight tests")
    require(all(x["reporting_set"] == "additional22" and x["alternative"] == "two-sided" for x in stats["tests"]), "Test scope changed")
    settings = [(stats["primary_block_length"], stats["primary_replicates"])] + [
        (x["block_length"], x["replicates"]) for x in stats["sensitivity_blocks"]]
    require(settings == [(20, 2000), (10, 1000), (40, 1000)], "Frozen draw settings changed")
    matrix = protocol["new_model_matrix"]
    require(matrix["label"] == "L2" and matrix["representation_id"] == REPRESENTATION
            and matrix["models"] == list(MODELS) and matrix["input_sets"]["M0"] == ["S"], "Wrong supplemental matrix")
    require(protocol["training"]["threshold"] == original_protocol["training"]["threshold"] == .5, "Threshold changed")
    return protocol, freeze, reference, helpers, original_protocol, original_sample, inputs, settings


def verify_run(run: Path, protocol_path: Path, freeze_path: Path, assets: list[str]) -> dict:
    summary = read_json(run / "run_summary.json")
    manifest = read_json(run / "run_manifest.json")
    require(summary.get("complete_all_25") is True, "Partial supplementary inference is forbidden")
    expected = {"tasks": 600, "tuned_tasks": 600, "constant_tasks": 0,
                "total_fit_count": 7800, "prediction_rows": 165600}
    for key, value in expected.items():
        require(summary.get(key) == value, f"Incomplete run count: {key}")
    require(summary["assets"] == assets, "New run asset order changed")
    for field, path in (("protocol_sha256", protocol_path), ("freeze_manifest_sha256", freeze_path)):
        require(summary[field] == sha256(path), f"New summary {field} mismatch")
        require(manifest[field] == summary[field], f"New manifest {field} mismatch")
    require(manifest["identity"]["protocol_sha256"] == summary["protocol_sha256"], "Run identity protocol mismatch")
    require(manifest["identity"]["supplement_freeze"]["manifest_sha256"] == summary["freeze_manifest_sha256"], "Run identity freeze mismatch")
    require(summary["run_fingerprint"] == manifest["run_fingerprint"], "New run identity mismatch")
    identity_hash = hashlib.sha256(json.dumps(manifest["identity"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(manifest["run_fingerprint"] == identity_hash, "Run fingerprint does not bind its identity")
    require(sha256(run / "all_predictions.csv") == summary["all_predictions_sha256"], "New prediction ledger changed")
    return summary


def load_new_predictions(path: Path, helpers, original_protocol: dict, assets: list[str], inputs: dict) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    required = [*PRED_KEYS, "Fold", "Actual", "Probability", "Prediction"]
    require(set(required).issubset(frame.columns), "Missing new prediction columns")
    require(not frame[required].isna().any().any(), "Missing new prediction values")
    require(not frame.duplicated(list(PRED_KEYS)).any(), "Duplicate new predictions")
    require(len(frame) == 165600, "Expected all 165600 new predictions")
    expected = {(a, p, REPRESENTATION, m, "L2", i) for a in assets for p in PERIODS for m in MODELS for i in ("M0", "M1")}
    keys = ["Asset", "Period", *CELL_KEYS]
    require(set(frame[keys].itertuples(index=False, name=None)) == expected, "New ledger must contain exactly 200 prescribed cells")
    require(frame.Actual.isin([0, 1]).all() and frame.Prediction.isin([0, 1]).all(), "Nonbinary new class values")
    probability = frame.Probability.to_numpy(float)
    require(np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all(), "Invalid new probabilities")
    require(np.array_equal(frame.Prediction, (probability >= .5).astype(int)), "Wrong new decision threshold")
    calendars = {}
    for key, cell in frame.groupby(keys, sort=False):
        asset, period, *_ = key
        expected_calendar = helpers.expected_calendar(inputs[asset], original_protocol, period)
        cell = cell.sort_values("Date").reset_index(drop=True)
        calendar = expected_calendar[["Date", "Fold"]].reset_index(drop=True)
        require(np.array_equal(cell[["Date", "Fold"]].to_numpy(), calendar.to_numpy()), f"New dates/folds mismatch: {key}")
        require(np.array_equal(cell.Actual, expected_calendar.LabelL2), f"New labels mismatch: {key}")
        if period in calendars:
            require(calendar.equals(calendars[period]), "Different calendars across assets")
        calendars[period] = calendar
        for _, fold in cell.groupby("Fold"):
            require(fold.Actual.nunique() == 2, f"Undefined fold BA: {key}")
    return frame.sort_values(list(PRED_KEYS)).reset_index(drop=True)


def arrays(frame: pd.DataFrame, assets: list[str], period: str, representation: str, label: str):
    selected = frame.loc[frame.Period.eq(period) & frame.Representation.eq(representation) & frame.Label.eq(label)]
    groups = selected.groupby(["Asset", "Model", "Input"], sort=False)
    first = groups.get_group((assets[0], MODELS[0], "M0")).sort_values("Date")
    y, p0, p1 = [], [], []
    for asset in assets:
        for model in MODELS:
            zero = groups.get_group((asset, model, "M0")).sort_values("Date")
            one = groups.get_group((asset, model, "M1")).sort_values("Date")
            for cell in (zero, one):
                require(np.array_equal(cell[["Date", "Fold"]], first[["Date", "Fold"]]), "Unpaired model/input calendars")
            require(np.array_equal(zero.Actual, one.Actual), "Unpaired model/input targets")
            y.append(zero.Actual.to_numpy(np.int8))
            p0.append(zero.Prediction.to_numpy(np.int8))
            p1.append(one.Prediction.to_numpy(np.int8))
    return (first.Date.to_numpy(str), first.Fold.to_numpy(int),
            np.stack(y, axis=1), np.stack(p0, axis=1), np.stack(p1, axis=1))


def align_saved_l1(saved: dict, assets: list[str], count: int) -> tuple[np.ndarray, np.ndarray]:
    archived_assets = saved["assets"].astype(str).tolist()
    keys = [tuple(x) for x in saved["effect_keys"].astype(str).tolist()]
    require(len(archived_assets) == len(set(archived_assets)) and set(archived_assets) == set(assets), "Bad archived effect assets")
    require(len(keys) == len(set(keys)), "Duplicate archived effect keys")
    wanted = [("main", model, "L1", "increment") for model in MODELS]
    require(all(x in keys for x in wanted), "Missing saved main L1 effects")
    draws, points = saved["effects"], saved["points"]
    require(draws.shape == (count, len(assets), len(keys)) and points.shape == (len(assets), len(keys)), "Malformed saved effect dimensions")
    require(np.isfinite(draws).all() and np.isfinite(points).all(), "Nonfinite archived effects")
    ap = [archived_assets.index(a) for a in assets]
    ep = [keys.index(k) for k in wanted]
    return points[ap][:, ep], draws[:, ap][:, :, ep]


def validate_indices(saved: dict, dates: np.ndarray, folds: np.ndarray, assets: list[str], count: int) -> np.ndarray:
    require(saved["assets"].astype(str).tolist() == assets, "Archived index asset order changed")
    require(saved["labels"].astype(str).tolist() == ["L1", "L2"], "Archived labels changed")
    require(np.array_equal(saved["dates"].astype(str), dates) and np.array_equal(saved["folds"], folds), "Archived draw calendar mismatch")
    indices = saved["indices"]
    require(np.issubdtype(indices.dtype, np.integer) and indices.shape == (count, len(dates)), "Malformed archived draw indices")
    require(((indices >= 0) & (indices < len(dates))).all(), "Archived index out of range")
    require(np.array_equal(folds[indices], np.broadcast_to(folds, indices.shape)), "An archived draw crosses a development-fold boundary")
    return indices


def paired_effects(l2_point: np.ndarray, l2_draws: np.ndarray, l1_point: np.ndarray, l1_draws: np.ndarray):
    require(l2_point.shape == l1_point.shape and l2_draws.shape == l1_draws.shape, "Cannot pair effect dimensions")
    return (np.concatenate((l2_point, l1_point - l2_point), axis=-1),
            np.concatenate((l2_draws, l1_draws - l2_draws), axis=-1))


def apply_supplement_holm(frame: pd.DataFrame, helpers) -> pd.DataFrame:
    out = frame.copy()
    out["HolmP"], out["HolmFamilySize"], out["SignificantHolm05"] = np.nan, 0, False
    out["FamilyID"] = ""
    out["InferenceRole"] = "descriptive companion"
    require(set(out.ReportingSet) == {"additional22", "original3", "all25"}, "Unexpected reporting sets")
    for block in sorted(out.BlockLength.unique()):
        mask = out.ReportingSet.eq("additional22") & out.BlockLength.eq(block)
        selected = out.loc[mask]
        triples = list(selected[["Effect", "Period", "Model"]].itertuples(index=False, name=None))
        require(len(triples) == 8 and set(triples) == expected_tests(), f"Incomplete or duplicated supplemental8: block{block}")
        require(selected.Representation.eq(REPRESENTATION).all(), "Original effects entered new family")
        adjusted = helpers.holm(selected.BootstrapP.to_numpy(float))
        out.loc[mask, "HolmP"] = adjusted
        out.loc[mask, "HolmFamilySize"] = 8
        out.loc[mask, "SignificantHolm05"] = adjusted < .05
        out.loc[mask, "FamilyID"] = FAMILY
        out.loc[mask, "InferenceRole"] = "post-hoc fixed-sample supplemental tests"
    descriptive = ~out.ReportingSet.eq("additional22")
    require(out.loc[descriptive, "BootstrapP"].isna().all(), "Descriptive groups must have no p-values")
    return out


def fold_scores(frame: pd.DataFrame, helpers) -> pd.DataFrame:
    rows = []
    keys = ["Asset", "Period", "Fold", *CELL_KEYS]
    for key, cell in frame.groupby(keys, sort=True):
        cell = cell.sort_values("Date")
        rows.append({**dict(zip(keys, key)), "Rows": len(cell), "StartDate": cell.Date.iloc[0],
                     "EndDate": cell.Date.iloc[-1], "InferenceRole": "descriptive fold only",
                     **helpers.point_metrics(cell.Actual.to_numpy(), cell.Prediction.to_numpy(), cell.Probability.to_numpy())})
    return pd.DataFrame(rows)


def check_original_points(reference: Path, original_metadata: dict, l1: dict, groups: dict) -> None:
    """Check archived per-stock and aggregated point summaries, without new tests."""
    for filename in ("asset_scores.csv", "aggregate_effects.csv"):
        require(sha256(reference / "saved_statistics" / filename) == original_metadata["output_files"][filename]["sha256"], f"Original point summary changed: {filename}")
    scores = pd.read_csv(reference / "saved_statistics/asset_scores.csv", float_precision="round_trip")
    aggregates = pd.read_csv(reference / "saved_statistics/aggregate_effects.csv", float_precision="round_trip")
    for period, points in l1.items():
        for a, asset in enumerate(groups["all25"]):
            for m, model in enumerate(MODELS):
                cell = scores.loc[scores.Asset.eq(asset) & scores.Period.eq(period) & scores.Representation.eq("main") & scores.Model.eq(model) & scores.Label.eq("L1")]
                require(len(cell) == 2 and set(cell.Input) == {"M0", "M1"}, "Incomplete original point summaries")
                ba = cell.set_index("Input").BalancedAccuracy
                require(np.isclose(points[a, m], ba["M1"] - ba["M0"], atol=1e-12, rtol=0), "Original L1 point/ledger discrepancy")
        for name, assets in groups.items():
            mean = points[[groups["all25"].index(a) for a in assets]].mean(axis=0)
            for m, model in enumerate(MODELS):
                cell = aggregates.loc[aggregates.ReportingSet.eq(name) & aggregates.Period.eq(period) & aggregates.Representation.eq("main") & aggregates.Model.eq(model) & aggregates.Label.eq("L1") & aggregates.Effect.eq("increment")]
                require(len(cell) == 3 and np.allclose(cell.Estimate, mean[m], atol=1e-12, rtol=0), "Original aggregate L1 point mismatch")


def analyse(protocol_path: Path, freeze_path: Path, reference: Path | None, run: Path, output: Path) -> dict:
    protocol, freeze, reference, helpers, op, sample, inputs, settings = verify_context(protocol_path, freeze_path, reference)
    run, output = run.resolve(), output.resolve()
    root = freeze_path.resolve().parent
    require(run.is_relative_to(root / "runs"), "New run must be inside the isolated supplement runs directory")
    require(output.is_relative_to(root / "statistics") and not output.is_relative_to(reference), "Output must be inside isolated supplement statistics")
    require(not output.exists() or not any(output.iterdir()), "Use a new empty output directory; completed statistics are immutable")
    groups, assets = reporting_sets(protocol), protocol["sample"]["all_assets"]
    summary = verify_run(run, protocol_path, freeze_path, assets)
    require(run.name == summary["run_fingerprint"] and output.name == summary["run_fingerprint"], "Run/statistics directory must identify the exact run fingerprint")
    new = load_new_predictions(run / "all_predictions.csv", helpers, op, assets, inputs)
    old = helpers.load_predictions(reference / "saved_run/all_predictions.csv", op, sample, inputs)
    original_metadata = read_json(reference / "saved_statistics/metadata.json")
    require(original_metadata.get("complete") is True, "Original statistics are incomplete")
    require(original_metadata["predictions_sha256"] == sha256(reference / "saved_run/all_predictions.csv"), "Original metadata/ledger mismatch")
    original_records = {(x["period"], x["block_length"]): x for x in original_metadata["bootstrap_metadata"]}
    require(set(original_records) == {(p, b) for p in PERIODS for b, _ in settings}, "Original draw records incomplete")
    l1_arrays, l2_arrays, l1_points = {}, {}, {}
    for period in PERIODS:
        l1_arrays[period] = arrays(old, assets, period, "main", "L1")
        l2_arrays[period] = arrays(new, assets, period, REPRESENTATION, "L2")
        d1, f1, y1, a1, b1 = l1_arrays[period]
        d2, f2, *_ = l2_arrays[period]
        require(np.array_equal(d1, d2) and np.array_equal(f1, f2), "Original L1/new L2 dates/folds differ")
        l1_points[period] = helpers.paired_ba_increment(y1, a1, b1, np.ones((1, len(d1)))).reshape(len(assets), len(MODELS))
    check_original_points(reference, original_metadata, l1_points, groups)
    scores = helpers.asset_point_scores(new)
    foldscores = fold_scores(new, helpers)
    require(len(scores) == 200 and len(foldscores) == 600, "Incomplete score tables")
    aggregate_scores = helpers.aggregate_point_scores(scores, sample)
    aggregates, asset_rows, fold_rows, records, archives = [], [], [], [], []
    for period in PERIODS:
        dates, folds, y2, p20, p21 = l2_arrays[period]
        _, _, y1, p10, p11 = l1_arrays[period]
        point2 = helpers.paired_ba_increment(y2, p20, p21, np.ones((1, len(dates)))).reshape(len(assets), len(MODELS))
        for fold in np.unique(folds):
            mask = folds == fold
            fp2 = helpers.paired_ba_increment(y2[mask], p20[mask], p21[mask], np.ones((1, int(mask.sum())))).reshape(len(assets), len(MODELS))
            fp1 = helpers.paired_ba_increment(y1[mask], p10[mask], p11[mask], np.ones((1, int(mask.sum())))).reshape(len(assets), len(MODELS))
            fp = np.concatenate((fp2, fp1 - fp2), axis=-1)
            for a, asset in enumerate(assets):
                for e, key in enumerate(EFFECT_KEYS):
                    fold_rows.append({"Asset": asset, "Period": period, "Fold": int(fold), **dict(zip(EFFECT_FIELDS, key)),
                                      "Rows": int(mask.sum()), "Estimate": fp[a, e], "InferenceRole": "descriptive fold only; not the period estimand"})
        for block, count in settings:
            record = original_records[(period, block)]
            indices_path = reference / "saved_statistics" / f"draw_indices_{period}_block{block}.npz"
            effects_path = reference / "saved_statistics" / f"bootstrap_effects_{period}_block{block}.npz"
            require(record["indices_file"] == indices_path.name and record["effects_file"] == effects_path.name, "Mismatched archived draw/effect record")
            require(sha256(indices_path) == record["indices_sha256"] and sha256(effects_path) == record["effects_sha256"], "Archived draw/effect hashes changed")
            require(record["retained_replicates"] == count, "Wrong archived replicate count")
            with np.load(indices_path, allow_pickle=False) as z:
                indices = validate_indices(z, dates, folds, assets, count)
            with np.load(effects_path, allow_pickle=False) as z:
                saved_point1, saved_draw1 = align_saved_l1(z, assets, count)
            require(np.allclose(saved_point1, l1_points[period], atol=1e-12, rtol=0), "Archived L1 points do not match original ledger")
            weights = helpers.indices_to_weights(indices, len(dates))
            # Both labels/all stocks must be class-valid on every unchanged draw.
            joint = np.concatenate((y1[:, ::len(MODELS)], y2[:, ::len(MODELS)]), axis=1)
            positives = weights @ joint.astype(float)
            require(((positives > 0) & (positives < len(dates))).all(), "Archived draw is class-invalid; no replacement is permitted")
            with threadpool_limits(limits=1):
                draw2 = helpers.paired_ba_increment(y2, p20, p21, weights).reshape(count, len(assets), len(MODELS))
            points, draws = paired_effects(point2, draw2, saved_point1, saved_draw1)
            archive_name = f"supplement_bootstrap_effects_{period}_block{block}.npz"
            archives.append((archive_name, points, draws, dates, folds, record["indices_sha256"], record["effects_sha256"]))
            records.append({"period": period, "block_length": block, "replicates": count,
                            "draw_indices_source": str(indices_path), "draw_indices_sha256": record["indices_sha256"],
                            "L1_effects_source": str(effects_path), "L1_effects_sha256": record["effects_sha256"],
                            "new_effects_file": archive_name, "new_draws_generated": 0, "draws_replaced": 0})
            for a, asset in enumerate(assets):
                for e, key in enumerate(EFFECT_KEYS):
                    asset_rows.append({"Asset": asset, "Period": period, "StockCount": 1, **dict(zip(EFFECT_FIELDS, key)),
                                       "BlockLength": block, **helpers.inference(points[a, e], draws[:, a, e], include_p=False),
                                       "HolmP": np.nan, "HolmFamilySize": 0, "SignificantHolm05": False,
                                       "FamilyID": "", "InferenceRole": "descriptive heterogeneity"})
            for name, members in groups.items():
                positions = [assets.index(a) for a in members]
                group_point, group_draws = points[positions].mean(axis=0), draws[:, positions].mean(axis=1)
                for e, key in enumerate(EFFECT_KEYS):
                    aggregates.append({"ReportingSet": name, "Period": period, "StockCount": len(members),
                                       **dict(zip(EFFECT_FIELDS, key)), "TestID": f"{key[3]}__{period}__{key[1]}",
                                       "BlockLength": block, **helpers.inference(group_point[e], group_draws[:, e], include_p=name == "additional22")})
    aggregate_effects = apply_supplement_holm(pd.DataFrame(aggregates), helpers)
    require(len(aggregate_effects) == 72 and len(asset_rows) == 600 and len(fold_rows) == 600, "Incomplete supplementary outputs")
    # Recheck every pinned original source before writing; never modify it.
    for relative, wanted in protocol["reference_package"]["source_fingerprints_sha256"].items():
        require(sha256(safe_child(reference, relative)) == wanted, f"Original source changed during analysis: {relative}")
    output.mkdir(parents=True, exist_ok=True)
    tables = {"asset_scores.csv": scores, "aggregate_scores.csv": aggregate_scores, "fold_scores.csv": foldscores,
              "aggregate_effects.csv": aggregate_effects, "asset_effects.csv": pd.DataFrame(asset_rows),
              "fold_effects.csv": pd.DataFrame(fold_rows)}
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    for name, points, draws, dates, folds, ihash, ehash in archives:
        np.savez_compressed(output / name, effects=draws, points=points, assets=np.asarray(assets),
                            effect_keys=np.asarray(EFFECT_KEYS), dates=dates, folds=folds,
                            source_indices_sha256=np.asarray(ihash), source_L1_effects_sha256=np.asarray(ehash))
    result = {"complete": True, "synthetic": False, "created_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha256(protocol_path), "freeze_manifest_sha256": sha256(freeze_path),
              "statistics_code_sha256": sha256(Path(__file__)), "run_fingerprint": summary["run_fingerprint"],
              "run_summary_sha256": sha256(run / "run_summary.json"), "predictions_sha256": sha256(run / "all_predictions.csv"),
              "original_statistics_metadata_sha256": sha256(reference / "saved_statistics/metadata.json"),
              "reference_source_hashes": protocol["reference_package"]["source_fingerprints_sha256"],
              "prediction_rows": len(new), "metric_cells": len(scores), "aggregate_effect_rows": len(aggregate_effects),
              "asset_effect_rows": len(asset_rows), "fold_effect_rows": len(fold_rows), "new_model_fits": 0,
              "new_draws_generated": 0, "bootstrap_metadata": records, "environment": freeze["environment"],
              "columns": {name: table.columns.tolist() for name, table in tables.items()},
              "dimension_order": {"bootstrap_effects": ["replicate", "asset", "effect"], "effect_key_fields": list(EFFECT_FIELDS)},
              "interpretation": {"aggregation": protocol["statistics"]["aggregation"],
                                 "intervals": protocol["statistics"]["interval"], "tests": protocol["statistics"]["null_test"],
                                 "family": FAMILY, "family_size": 8, "family_scope": protocol["statistics"]["family_scope"],
                                 "uncertainty_scope": protocol["statistics"]["uncertainty_scope"],
                                 "original_results": "Original main12 and secondary4 outputs retained byte-for-byte; no combined FWER claim"},
              "output_files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(output.iterdir()) if p.is_file()}}
    (output / "metadata.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return result


def synthetic_self_test(helpers) -> dict:
    """Deterministic mathematical fixture only: no stock data and no file writes."""
    assets = ["SYN_A", "SYN_B", "SYN_C"]
    dates = np.asarray([f"synthetic_{i}" for i in range(6)])
    folds = np.asarray([1, 1, 1, 2, 2, 2])
    # Every asset has both classes; unequal prevalence exposes stock/day pooling.
    ya = np.asarray([[0, 0, 1], [0, 1, 1], [1, 1, 1], [0, 0, 0], [0, 1, 1], [1, 1, 1]], dtype=np.int8)
    y = np.repeat(ya, 2, axis=1)
    p0 = np.zeros_like(y)
    p1 = y.copy()
    p1[1, 2] = 0
    p1[4, 4:] = 0
    indices = np.asarray([[0, 1, 2, 3, 4, 5], [0, 0, 2, 3, 4, 5],
                          [0, 1, 2, 3, 3, 5], [0, 1, 2, 3, 4, 4]], dtype=np.int16)
    archive = {"assets": np.asarray(assets), "labels": np.asarray(["L1", "L2"]),
               "dates": dates, "folds": folds, "indices": indices}
    validate_indices(archive, dates, folds, assets, len(indices))
    weights = helpers.indices_to_weights(indices, len(dates))
    point = helpers.paired_ba_increment(y, p0, p1, np.ones((1, len(dates)))).reshape(3, 2)
    draws = helpers.paired_ba_increment(y, p0, p1, weights).reshape(4, 3, 2)
    for b, ix in enumerate(indices):
        for a in range(3):
            for m in range(2):
                j = a * 2 + m
                expected = helpers.point_metrics(y[ix, j], p1[ix, j], p1[ix, j])["BalancedAccuracy"] - helpers.point_metrics(y[ix, j], p0[ix, j], p0[ix, j])["BalancedAccuracy"]
                require(np.isclose(draws[b, a, m], expected, atol=1e-12, rtol=0), "Synthetic paired BA failed")
    pooled = helpers.point_metrics(y[:, ::2].ravel(), p1[:, ::2].ravel(), p1[:, ::2].ravel())["BalancedAccuracy"] - .5
    require(not np.isclose(point[:, 0].mean(), pooled), "Synthetic fixture failed to distinguish equal-asset versus pooled BA")
    # Deliberately permute both asset and effect axes; draw axis must remain intact.
    saved_points = point + np.asarray([[.01, .02], [.03, .04], [.05, .06]])
    saved_draws = draws + np.arange(24).reshape(4, 3, 2) / 1000
    saved = {"assets": np.asarray(assets[::-1]),
             "effect_keys": np.asarray([("main", "XGBoost", "L1", "increment"), ("main", "LR", "L1", "increment")]),
             "points": saved_points[::-1, ::-1], "effects": saved_draws[:, ::-1, ::-1]}
    ap, ad = align_saved_l1(saved, assets, 4)
    require(np.array_equal(ap, saved_points) and np.array_equal(ad, saved_draws), "Synthetic key/asset alignment failed")
    ep, ed = paired_effects(point, draws, ap, ad)
    require(np.array_equal(ep[:, 2:], saved_points - point) and np.array_equal(ed[:, :, 2:], saved_draws - draws), "Synthetic same-draw subtraction failed")
    invalid = {**archive, "dates": dates[::-1]}
    try:
        validate_indices(invalid, dates, folds, assets, 4)
    except ValueError:
        pass
    else:
        raise ValueError("Synthetic calendar mismatch was not rejected")
    rows = []
    pvalues = [.001, .01, .02, .03, .04, .06, .2, .9]
    for block in (20, 10, 40):
        for group in ("additional22", "all25", "original3"):
            for k, (effect, period, model) in enumerate(sorted(expected_tests())):
                rows.append({"ReportingSet": group, "Representation": REPRESENTATION, "Effect": effect,
                             "Period": period, "Model": model, "BlockLength": block,
                             "BootstrapP": pvalues[k] if group == "additional22" else np.nan})
    out = apply_supplement_holm(pd.DataFrame(rows), helpers)
    for block in (20, 10, 40):
        family = out.loc[out.ReportingSet.eq("additional22") & out.BlockLength.eq(block)]
        require(len(family) == 8 and np.allclose(family.HolmP, [.008, .07, .12, .15, .16, .18, .4, .9], atol=1e-12, rtol=0), "Synthetic Holm8 failed")
    require(out.loc[~out.ReportingSet.eq("additional22"), "HolmP"].isna().all(), "Synthetic descriptive p-value leak")
    try:
        apply_supplement_holm(pd.concat([pd.DataFrame(rows), pd.DataFrame(rows[:1])], ignore_index=True), helpers)
    except ValueError:
        pass
    else:
        raise ValueError("Synthetic duplicated family was not rejected")
    return {"synthetic": True, "passed": True, "actual_stock_data_consumed": False,
            "new_model_fits": 0, "real_supplementary_inference": False, "files_written": 0,
            "checks": ["paired BA against direct class-balanced scores", "equal-asset aggregation differs from pooled BA",
                       "archive date/fold validation and calendar mismatch rejection", "asset/effect-key permutation alignment",
                       "same-replicate L1-minus-L2 subtraction", "eight-test Holm family separately for blocks 20/10/40",
                       "no descriptive p-values", "duplicate family rejection"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--reference-package", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute-inference", action="store_true", help="Explicitly execute frozen supplementary statistics; no fitting")
    mode.add_argument("--synthetic-self-test", action="store_true", help="Only deterministic artificial-array checks; no result files")
    args = parser.parse_args()
    if args.synthetic_self_test:
        require(args.run is None and args.output is None, "Synthetic mode cannot consume a run or write outputs")
        reference = args.reference_package
        if reference is None:
            reference = Path(read_json(args.protocol)["reference_package"]["path"])
        result = synthetic_self_test(load_helpers(reference))
    else:
        require(args.run is not None and args.output is not None, "Real statistics require --run and --output")
        freeze = args.freeze or args.protocol.resolve().parents[1] / "supplement_freeze_manifest.json"
        result = analyse(args.protocol, freeze, args.reference_package, args.run, args.output)
        result = {key: result[key] for key in ("complete", "synthetic", "prediction_rows", "metric_cells", "aggregate_effect_rows", "asset_effect_rows", "new_model_fits", "new_draws_generated")}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
