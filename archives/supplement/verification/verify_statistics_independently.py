#!/usr/bin/env python3
"""Independent read-only validation of completed supplemental statistics.

No training or production statistics driver is imported or executed. This script
uses direct resampled confusion counts, rather than the frozen adapter's weight
matrix helper, and implements Holm step-down adjustment independently. It writes
only its audit report to the verification directory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

MODELS = ("LR", "XGBoost")
PERIODS = ("development", "audit")
EFFECTS = ("L2_increment_S_control", "matched_input_L1_minus_L2")
METRICS = ("BalancedAccuracy", "Accuracy", "MacroF1", "ROCAUC", "ActualPositiveShare", "PredictedPositiveShare")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def same(actual, expected, message, tolerance=1e-12):
    check(np.allclose(actual, expected, atol=tolerance, rtol=0, equal_nan=True), message)


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def metrics(cell):
    y, predicted = cell.Actual.to_numpy(bool), cell.Prediction.to_numpy(bool)
    check(y.any() and (~y).any(), "Undefined class-balanced score")
    ba = .5 * (predicted[y].mean() + (~predicted[~y]).mean())
    return [ba, accuracy_score(y, predicted), f1_score(y, predicted, average="macro", zero_division=0),
            roc_auc_score(y, cell.Probability.to_numpy()), y.mean(), predicted.mean()]


def direct_increments(y, p0, p1, indices):
    """Compute each draw from explicitly indexed rows, without weight matrices."""
    result = np.empty((len(indices), *y.shape[1:]), dtype=np.float64)
    for start in range(0, len(indices), 100):
        ix = indices[start:start + 100]
        yy = y[ix].astype(bool)
        pp0, pp1 = p0[ix].astype(bool), p1[ix].astype(bool)
        positives, negatives = yy.sum(axis=1), (~yy).sum(axis=1)
        check((positives > 0).all() and (negatives > 0).all(), "Class-invalid retained draw")
        ba0 = .5 * (((yy & pp0).sum(axis=1) / positives) + (((~yy) & (~pp0)).sum(axis=1) / negatives))
        ba1 = .5 * (((yy & pp1).sum(axis=1) / positives) + (((~yy) & (~pp1)).sum(axis=1) / negatives))
        result[start:start + len(ix)] = ba1 - ba0
    return result


def independent_holm(p):
    ranked = sorted(enumerate(p), key=lambda x: (x[1], x[0]))
    adjusted = np.empty(len(p))
    previous = 0.0
    for rank, (position, value) in enumerate(ranked):
        previous = max(previous, (len(p) - rank) * value)
        adjusted[position] = min(1.0, previous)
    return adjusted


def validate(root, fingerprint):
    protocol_path = root / "protocol/supplement_protocol.json"
    freeze_path = root / "supplement_freeze_manifest.json"
    protocol, freeze = read(protocol_path), read(freeze_path)
    reference = Path(protocol["reference_package"]["path"])
    if not reference.is_absolute():
        reference = root / reference
    run, statistics = root / "runs" / fingerprint, root / "statistics" / fingerprint
    summary, metadata = read(run / "run_summary.json"), read(statistics / "metadata.json")
    assets = protocol["sample"]["all_assets"]
    groups = {"all25": assets, "original3": protocol["sample"]["original_assets"],
              "additional22": protocol["sample"]["additional_assets"]}
    check(metadata["complete"] and not metadata["synthetic"], "Statistics incomplete or synthetic")
    check(summary["complete_all_25"] and summary["tasks"] == 600 and summary["total_fit_count"] == 7800, "Training incomplete")
    check(metadata["run_fingerprint"] == summary["run_fingerprint"] == fingerprint, "Run identity mismatch")
    check(metadata["protocol_sha256"] == summary["protocol_sha256"] == freeze["protocol_sha256"] == digest(protocol_path), "Protocol hash mismatch")
    check(metadata["freeze_manifest_sha256"] == summary["freeze_manifest_sha256"] == digest(freeze_path), "Freeze hash mismatch")
    for relative, entry in freeze["implementation_files"].items():
        check(digest(root / relative) == entry["sha256"] and (root / relative).stat().st_size == entry["bytes"], "Frozen implementation changed")
    for relative, wanted in protocol["reference_package"]["source_fingerprints_sha256"].items():
        check(digest(reference / relative) == wanted, f"Original source changed: {relative}")
    check(digest(run / "all_predictions.csv") == summary["all_predictions_sha256"] == metadata["predictions_sha256"], "New prediction hash mismatch")
    check(len(metadata["output_files"]) == 12, "Unexpected statistics file count")
    for filename, entry in metadata["output_files"].items():
        check(digest(statistics / filename) == entry["sha256"] and (statistics / filename).stat().st_size == entry["bytes"], f"Output hash mismatch: {filename}")
    check(metadata["new_model_fits"] == metadata["new_draws_generated"] == 0, "Statistics regenerated fits or draws")
    check(len(metadata["bootstrap_metadata"]) == 6 and all(x["draws_replaced"] == 0 for x in metadata["bootstrap_metadata"]), "Draw replacement or incomplete bootstrap records")
    new, old = csv(run / "all_predictions.csv"), csv(reference / "saved_run/all_predictions.csv")
    check(len(new) == 165600, "Incomplete new predictions")
    keys = ["Asset", "Period", "Representation", "Model", "Label", "Input", "Date"]
    check(not new.duplicated(keys).any() and not new.isna().any().any(), "Duplicate/missing new predictions")
    check(new.Representation.eq("supplement_L2_S").all() and new.Label.eq("L2").all(), "Wrong new prediction matrix")
    check(new.Actual.isin([0, 1]).all() and new.Prediction.isin([0, 1]).all(), "Nonbinary predictions")
    check(np.isfinite(new.Probability).all() and new.Probability.between(0, 1).all(), "Bad new probabilities")
    check(np.array_equal(new.Prediction, new.Probability.ge(.5)), "New threshold mismatch")
    old = old.loc[old.Representation.eq("main") & old.Label.eq("L1")].copy()
    ng = {k: g.sort_values("Date").reset_index(drop=True) for k, g in new.groupby(["Asset", "Period", "Model", "Input"])}
    og = {k: g.sort_values("Date").reset_index(drop=True) for k, g in old.groupby(["Asset", "Period", "Model", "Input"])}
    expected_cells = {(a, p, m, i) for a in assets for p in PERIODS for m in MODELS for i in ("M0", "M1")}
    check(set(ng) == expected_cells and set(og) == expected_cells, "Incomplete paired cells")
    original_protocol = read(reference / "research/cross_industry/protocol.json")
    original_freeze = read(reference / "research/cross_industry/freeze_manifest.json")
    expected_calendars = {}
    for asset in assets:
        relative = f"newdata/model_inputs/{asset}.csv"
        path = reference / "research/cross_industry" / relative
        check(digest(path) == original_freeze["data_and_audit_files"][relative]["sha256"], "Original model input changed")
        source = csv(path)
        for period in PERIODS:
            if period == "development":
                segments = []
                for fold in original_protocol["calendar_design"]["outer_folds"]:
                    segment = source.loc[source.Date.between(fold["test_start"], fold["test_end"])].copy()
                    segment["Fold"] = fold["fold"]
                    check(len(segment) == 250, "Wrong development segment")
                    segments.append(segment)
                expected = pd.concat(segments, ignore_index=True)
            else:
                start, end = original_protocol["calendar_design"]["retrospective_audit_origins"]
                expected = source.loc[source.Date.between(start, end)].reset_index(drop=True)
                expected["Fold"] = 6
                check(len(expected) == 406, "Wrong audit segment")
            expected_calendars[asset, period] = expected
            for model in MODELS:
                for inp in ("M0", "M1"):
                    for group, label in ((ng, "LabelL2"), (og, "LabelL1")):
                        cell = group[asset, period, model, inp]
                        check(np.array_equal(cell[["Date", "Fold"]], expected[["Date", "Fold"]]), "Cell calendar mismatch")
                        check(np.array_equal(cell.Actual, expected[label]), "Cell target mismatch")
    scores = csv(statistics / "asset_scores.csv")
    fold_scores = csv(statistics / "fold_scores.csv")
    aggregate_scores = csv(statistics / "aggregate_scores.csv")
    check((len(scores), len(fold_scores), len(aggregate_scores)) == (200, 600, 24), "Wrong score table dimensions")
    score_map = scores.set_index(["Asset", "Period", "Model", "Input"])
    fold_score_map = fold_scores.set_index(["Asset", "Period", "Model", "Input", "Fold"])
    for key, cell in ng.items():
        same(score_map.loc[key, list(METRICS)].to_numpy(float), metrics(cell), "Asset score mismatch")
        check(score_map.loc[key, "Rows"] == len(cell), "Asset score row count mismatch")
        for fold, part in cell.groupby("Fold"):
            same(fold_score_map.loc[(*key, fold), list(METRICS)].to_numpy(float), metrics(part), "Fold score mismatch")
    for row in aggregate_scores.itertuples():
        expected = np.asarray([metrics(ng[a, row.Period, row.Model, row.Input]) for a in groups[row.ReportingSet]]).mean(axis=0)
        same([getattr(row, k) for k in METRICS], expected, "Equal-asset aggregate score mismatch")
    aggregate_effects = csv(statistics / "aggregate_effects.csv")
    asset_effects = csv(statistics / "asset_effects.csv")
    fold_effects = csv(statistics / "fold_effects.csv")
    check((len(aggregate_effects), len(asset_effects), len(fold_effects)) == (72, 600, 600), "Wrong effect table dimensions")
    check(aggregate_effects.loc[~aggregate_effects.ReportingSet.eq("additional22"), ["BootstrapP", "HolmP"]].isna().all().all(), "Descriptive aggregate p-value leak")
    check(asset_effects[["BootstrapP", "HolmP"]].isna().all().all(), "Per-stock p-value leak")
    check(not any(x in fold_effects.columns for x in ("BootstrapP", "HolmP", "SignificantHolm05")), "Per-fold inference leak")
    aemap = asset_effects.set_index(["Asset", "Period", "Model", "Effect", "BlockLength"])
    femap = fold_effects.set_index(["Asset", "Period", "Model", "Effect", "Fold"])
    gemap = aggregate_effects.set_index(["ReportingSet", "Period", "Model", "Effect", "BlockLength"])
    original_asset_scores = csv(reference / "saved_statistics/asset_scores.csv").set_index(["Asset", "Period", "Representation", "Model", "Label", "Input"])
    max_l2_draw_error, max_l1_draw_error, max_gamma_error = 0.0, 0.0, 0.0
    checked_draw_values = 0
    draw_records = []
    for period in PERIODS:
        calendar = expected_calendars[assets[0], period]
        dates, folds = calendar.Date.to_numpy(str), calendar.Fold.to_numpy(int)
        new_arrays, old_arrays = [], []
        for groupset, collector in ((ng, new_arrays), (og, old_arrays)):
            for field, inp in (("Actual", "M0"), ("Prediction", "M0"), ("Prediction", "M1")):
                collector.append(np.stack([groupset[a, period, m, inp][field].to_numpy(np.int8) for a in assets for m in MODELS], axis=1).reshape(len(dates), 25, 2))
        point2 = direct_increments(*new_arrays, np.arange(len(dates))[None, :])[0]
        point1 = direct_increments(*old_arrays, np.arange(len(dates))[None, :])[0]
        for a, asset in enumerate(assets):
            for m, model in enumerate(MODELS):
                original_point = original_asset_scores.loc[(asset, period, "main", model, "L1", "M1"), "BalancedAccuracy"] - original_asset_scores.loc[(asset, period, "main", model, "L1", "M0"), "BalancedAccuracy"]
                same(point1[a, m], original_point, "Original L1 point summary mismatch")
        for fold in np.unique(folds):
            ix = np.where(folds == fold)[0][None, :]
            fp2, fp1 = direct_increments(*new_arrays, ix)[0], direct_increments(*old_arrays, ix)[0]
            for a, asset in enumerate(assets):
                for m, model in enumerate(MODELS):
                    same(femap.loc[(asset, period, model, EFFECTS[0], fold), "Estimate"], fp2[a, m], "Fold L2 effect mismatch")
                    same(femap.loc[(asset, period, model, EFFECTS[1], fold), "Estimate"], fp1[a, m] - fp2[a, m], "Fold Gamma mismatch")
        for block, count in ((20, 2000), (10, 1000), (40, 1000)):
            index_path = reference / f"saved_statistics/draw_indices_{period}_block{block}.npz"
            l1_path = reference / f"saved_statistics/bootstrap_effects_{period}_block{block}.npz"
            new_path = statistics / f"supplement_bootstrap_effects_{period}_block{block}.npz"
            with np.load(index_path, allow_pickle=False) as source:
                check(source["assets"].tolist() == assets and source["labels"].tolist() == ["L1", "L2"], "Index archive dimensions changed")
                check(np.array_equal(source["dates"], dates) and np.array_equal(source["folds"], folds), "Index archive calendar mismatch")
                indices = source["indices"]
                check(indices.shape == (count, len(dates)), "Wrong index dimensions")
                check(np.array_equal(folds[indices], np.broadcast_to(folds, indices.shape)), "Draw crosses development fold")
            with np.load(l1_path, allow_pickle=False) as source:
                aps = [source["assets"].tolist().index(a) for a in assets]
                oldkeys = [tuple(k) for k in source["effect_keys"].tolist()]
                eps = [oldkeys.index(("main", m, "L1", "increment")) for m in MODELS]
                l1points = source["points"][aps][:, eps]
                l1draws = source["effects"][:, aps][:, :, eps]
            with np.load(new_path, allow_pickle=False) as source:
                check(source["assets"].tolist() == assets, "New archive asset order mismatch")
                check(np.array_equal(source["dates"], dates) and np.array_equal(source["folds"], folds), "New archive calendar mismatch")
                check(source["source_indices_sha256"].item() == digest(index_path) and source["source_L1_effects_sha256"].item() == digest(l1_path), "New archive source binding mismatch")
                newkeys = [tuple(k) for k in source["effect_keys"].tolist()]
                expected = [("supplement_L2_S", m, "L2", EFFECTS[0]) for m in MODELS] + [("supplement_L2_S", m, "L1_minus_L2", EFFECTS[1]) for m in MODELS]
                check(newkeys == expected, "New effect keys changed")
                points, draws = source["points"], source["effects"]
            check(points.shape == (25, 4) and draws.shape == (count, 25, 4), "Wrong new distribution shape")
            same(points[:, :2], point2, "New L2 points differ from ledger BA")
            same(l1points, point1, "Archived L1 points differ from ledger BA")
            check(np.array_equal(points[:, 2:], l1points - points[:, :2]), "Gamma points are not exact paired subtraction")
            check(np.array_equal(draws[:, :, 2:], l1draws - draws[:, :, :2]), "Gamma draws are not exact paired subtraction")
            direct2 = direct_increments(*new_arrays, indices)
            direct1 = direct_increments(*old_arrays, indices)
            err2 = float(np.max(np.abs(direct2 - draws[:, :, :2])))
            err1 = float(np.max(np.abs(direct1 - l1draws)))
            errg = float(np.max(np.abs((direct1 - direct2) - draws[:, :, 2:])))
            same(direct2, draws[:, :, :2], "New L2 bootstrap does not match direct resampling")
            same(direct1, l1draws, "Original L1 bootstrap does not match identical direct resampling")
            max_l2_draw_error, max_l1_draw_error, max_gamma_error = max(max_l2_draw_error, err2), max(max_l1_draw_error, err1), max(max_gamma_error, errg)
            checked_draw_values += draws.size
            for e, (_, model, _, effect) in enumerate(newkeys):
                for a, asset in enumerate(assets):
                    row = aemap.loc[(asset, period, model, effect, block)]
                    same(row.Estimate, points[a, e], "Asset effect point mismatch")
                    same([row.CILower, row.CIUpper], np.percentile(draws[:, a, e], [2.5, 97.5]), "Asset percentile interval mismatch")
                for name, members in groups.items():
                    ix = [assets.index(a) for a in members]
                    estimate, distribution = points[ix, e].mean(), draws[:, ix, e].mean(axis=1)
                    row = gemap.loc[(name, period, model, effect, block)]
                    same(row.Estimate, estimate, "Aggregate effect is not equal-asset mean")
                    same([row.CILower, row.CIUpper], np.percentile(distribution, [2.5, 97.5]), "Aggregate percentile interval mismatch")
                    check(row.StockCount == len(ix) and row.Replicates == count, "Aggregate reporting dimensions mismatch")
                    if name == "additional22":
                        raw = (1 + np.count_nonzero(np.abs(distribution - estimate) >= abs(estimate))) / (count + 1)
                        same(row.BootstrapP, raw, "Centered bootstrap p-value mismatch")
            draw_records.append({"period": period, "block_length": block, "replicates": count,
                                 "L2_direct_resample_max_abs_error": err2, "L1_direct_resample_max_abs_error": err1,
                                 "Gamma_direct_resample_max_abs_error": errg, "Gamma_saved_subtraction_exact": True})
            print(json.dumps({"validated": period, "block": block, "replicates": count}), flush=True)
    family_report = []
    expected_tests = {(effect, period, model) for effect in EFFECTS for period in PERIODS for model in MODELS}
    for block in (20, 10, 40):
        family = aggregate_effects.loc[aggregate_effects.ReportingSet.eq("additional22") & aggregate_effects.BlockLength.eq(block)]
        check(len(family) == 8 and set(family[["Effect", "Period", "Model"]].itertuples(index=False, name=None)) == expected_tests, "Wrong supplemental8 membership")
        same(family.HolmP.to_numpy(), independent_holm(family.BootstrapP.to_numpy()), "Independent Holm correction mismatch")
        check(family.HolmFamilySize.eq(8).all() and family.FamilyID.eq("posthoc_L2_S_supplement_8").all(), "Wrong family labeling")
        check(np.array_equal(family.SignificantHolm05, family.HolmP.lt(.05)), "Significance flags differ from adjusted p-values")
        family_report.append({"block_length": block, "family_size": 8, "significant_count": int(family.SignificantHolm05.sum()), "minimum_HolmP": float(family.HolmP.min())})
    # All archived original families and sources must still be unchanged.
    for relative, wanted in protocol["reference_package"]["source_fingerprints_sha256"].items():
        check(digest(reference / relative) == wanted, f"Original source changed during review: {relative}")
    primary = aggregate_effects.loc[aggregate_effects.ReportingSet.eq("additional22") & aggregate_effects.BlockLength.eq(20)]
    results = []
    for row in primary.itertuples():
        results.append({"period": row.Period, "model": row.Model, "effect": row.Effect,
                        "estimate_percentage_points": row.Estimate * 100,
                        "pointwise_CI_percentage_points": [row.CILower * 100, row.CIUpper * 100],
                        "raw_bootstrap_p": row.BootstrapP, "Holm_p": row.HolmP, "significant_Holm05": bool(row.SignificantHolm05)})
    return {"passed": True, "review_type": "independent completed-results numerical validation",
            "created_utc": datetime.now(timezone.utc).isoformat(), "run_fingerprint": fingerprint,
            "script_sha256": digest(__file__), "frozen_code_modified": False, "model_fits_performed": 0,
            "production_statistics_driver_executed": False, "new_bootstrap_draws_generated": 0,
            "input_hashes": {"statistics_metadata": digest(statistics / "metadata.json"), "predictions": digest(run / "all_predictions.csv"),
                             "protocol": digest(protocol_path), "freeze": digest(freeze_path)},
            "counts": {"new_prediction_rows": len(new), "asset_metric_cells": len(scores), "fold_metric_cells": len(fold_scores),
                       "aggregate_metric_cells": len(aggregate_scores), "aggregate_effect_rows": len(aggregate_effects),
                       "asset_effect_rows": len(asset_effects), "fold_effect_rows": len(fold_effects),
                       "raw_pvalues_and_Holm_values_independently_recomputed": 24,
                       "aggregate_CIs_recomputed": 72, "asset_CIs_recomputed": 600,
                       "saved_supplementary_distribution_values_checked": checked_draw_values},
            "maximum_absolute_errors": {"L2_direct_bootstrap": max_l2_draw_error, "L1_direct_bootstrap": max_l1_draw_error, "Gamma_direct_bootstrap": max_gamma_error},
            "checks_passed": ["frozen protocol/code/reference hashes and output hashes", "complete new prediction schema and fixed 0.5 threshold",
                              "all original/new calendars and labels match frozen model inputs", "all 200 asset and 600 fold cells: six metrics independently recomputed",
                              "24 equal-asset aggregate metric cells", "development period BA computed on concatenated OOF rows",
                              "all original L1 and new L2 point effects from prediction ledgers", "600 descriptive fold effects",
                              "six unchanged joint index archives and within-fold dates", "both classes on every retained asset/model draw",
                              "all original L1 and new L2 bootstrap effects from direct indexed confusion counts",
                              "all Gamma points and draws exactly original L1 minus paired new L2", "all 72 aggregate and 600 asset percentile CIs",
                              "24 centered two-sided bootstrap p-values", "24 independently recomputed Holm values, eight per block",
                              "all25/original3/asset/fold outputs have no inferential p-values", "original archived sources/families unchanged"],
            "draw_checks": draw_records, "Holm_families": family_report, "primary_results": results,
            "additional22_pointwise_intervals_excluding_zero": [
                {"period": row.Period, "model": row.Model, "effect": row.Effect, "block_length": row.BlockLength,
                 "pointwise_CI_percentage_points": [row.CILower * 100, row.CIUpper * 100],
                 "raw_bootstrap_p": row.BootstrapP, "Holm_p": row.HolmP,
                 "significant_Holm05": bool(row.SignificantHolm05)}
                for row in aggregate_effects.loc[aggregate_effects.ReportingSet.eq("additional22") &
                                                 (aggregate_effects.CILower.gt(0) | aggregate_effects.CIUpper.lt(0))].itertuples()],
            "interpretation": {"new_L2_increment": "Effect of adding six features to fitted empirical S baseline under L2; all four block20 tests have Holm p=1.",
                               "Gamma": "Difference of increments (original main L1 minus new empirical-S L2); not a difference of absolute model BA or a causal label effect.",
                               "uncertainty": "Pointwise percentile intervals; fixed-stock/fitted-prediction conditional, post-hoc retrospective supplement.",
                               "negative_results": "Non-significance does not establish equivalence, absence of information in S, or absence of any technical-feature predictability.",
                               "multiplicity": "Supplemental8 alone, separately by block; no combined original12-plus-supplement8 FWER claim.",
                               "sensitivity_interval_caution": "Block40 development LR Gamma has a pointwise interval below zero and raw p about 0.031, but Holm p about 0.248. All Holm-adjusted tests remain nonsignificant; do not claim all sensitivity intervals include zero."}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-fingerprint", required=True)
    args = parser.parse_args()
    report = validate(args.root.resolve(), args.run_fingerprint)
    output = args.root.resolve() / "verification/independent_statistics_review.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "report": str(output), "counts": report["counts"], "Holm_families": report["Holm_families"]}, indent=2))


if __name__ == "__main__":
    main()
