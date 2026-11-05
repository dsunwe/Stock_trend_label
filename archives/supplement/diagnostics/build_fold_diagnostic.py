#!/usr/bin/env python3
"""Describe frozen OOF predictions by fold; never fit or run inference.

All writes are restricted to this diagnostics directory.  The source package is
read-only.  The fold summaries are a post-hoc diagnostic, not the original
concatenated-OOF estimand.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(HERE / "render_cache")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def load(path: Path):
    return json.loads(path.read_text())


def ba(y: np.ndarray, pred: np.ndarray) -> tuple[float, int, int]:
    n0, n1 = int(np.sum(y == 0)), int(np.sum(y == 1))
    require(n0 > 0 and n1 > 0, "Each source cell must contain both classes")
    value = .5 * (np.sum((y == 0) & (pred == 0)) / n0
                  + np.sum((y == 1) & (pred == 1)) / n1)
    require(abs(value - balanced_accuracy_score(y, pred)) <= 1e-14,
            "Confusion-count BA disagrees with sklearn")
    return float(value), n0, n1


def main() -> None:
    started = datetime.now(timezone.utc).isoformat()
    package = HERE.parent / "reference_snapshot"
    study = package / "research/cross_industry"
    protocol_path, sample_path = study / "protocol.json", study / "sample_manifest.json"
    freeze_path = study / "freeze_manifest.json"
    ledger_path = package / "saved_run/all_predictions.csv"
    summary_path = package / "saved_run/run_summary.json"
    statistics_metadata_path = package / "saved_statistics/metadata.json"
    original_effects_path = package / "saved_statistics/aggregate_effects.csv"
    sources = [protocol_path, sample_path, freeze_path, ledger_path, summary_path,
               statistics_metadata_path, original_effects_path]
    before = {str(p.relative_to(package)): sha256(p) for p in sources}
    protocol, sample, freeze = load(protocol_path), load(sample_path), load(freeze_path)
    run_summary = load(summary_path)
    metadata = load(statistics_metadata_path)
    for relative in ("protocol.json", "sample_manifest.json"):
        require(sha256(study / relative) == freeze["source_files"][relative]["sha256"],
                f"Frozen source hash mismatch: {relative}")
    require(sha256(ledger_path) == run_summary["all_predictions_sha256"],
            "Prediction ledger does not match the original run summary")
    require(sha256(original_effects_path) == metadata["output_files"]["aggregate_effects.csv"]["sha256"],
            "Original effect summary hash mismatch")
    assets = sample["expansion_assets"]
    require(len(assets) == len(set(assets)) == 22, "Expected 22 distinct additional assets")
    require(set(assets).isdisjoint(sample["original_assets"]), "Reporting groups overlap")
    specs = {x["fold"]: x for x in protocol["calendar_design"]["outer_folds"]}
    require(set(specs) == set(range(1, 6)), "Expected five development folds")
    models, labels, inputs = ("LR", "XGBoost"), ("L1", "L2"), ("M0", "M1")
    reference = {}
    common_dates = {}
    input_hashes = {}
    for asset in assets:
        relative = f"newdata/model_inputs/{asset}.csv"
        p = study / relative
        digest = sha256(p)
        require(digest == freeze["data_and_audit_files"][relative]["sha256"],
                f"Frozen input hash mismatch: {asset}")
        input_hashes[relative] = digest
        frame = pd.read_csv(p, float_precision="round_trip")
        for fold, spec in specs.items():
            part = frame.loc[frame.Date.between(spec["test_start"], spec["test_end"])].copy()
            require(len(part) == spec["test_rows"] == 250, "Unexpected frozen test count")
            dates = part.Date.tolist()
            require(len(dates) == len(set(dates)) and dates == sorted(dates),
                    "Frozen test dates duplicated or unordered")
            if fold in common_dates:
                require(dates == common_dates[fold], "Additional assets have different calendars")
            common_dates[fold] = dates
            reference[(asset, fold)] = part.set_index("Date")

    ledger = pd.read_csv(ledger_path, float_precision="round_trip")
    require(len(ledger) == run_summary["prediction_rows"] == 496800,
            "Original complete ledger row count differs")
    selected = ledger.loc[ledger.Asset.isin(assets) & ledger.Period.eq("development")
                          & ledger.Representation.eq("main")].copy()
    key = ["Fold", "Model", "Label", "Asset", "Input"]
    require(len(selected) == 220000, "Expected 220000 selected saved prediction rows")
    require(not selected.duplicated(key + ["Date"]).any(), "Duplicate input-cell date")
    grouped = selected.groupby(key, sort=False)
    expected = {(f, m, lab, a, inp) for f in specs for m in models for lab in labels
                for a in assets for inp in inputs}
    require(set(grouped.groups) == expected and len(grouped) == 880,
            "Incomplete 880-cell source matrix")
    threshold = protocol["training"]["threshold"]
    scores = {}
    for cell_key, part in grouped:
        fold, model, label, asset, inp = cell_key
        part = part.sort_values("Date")
        expected_frame = reference[(asset, fold)]
        require(part.Date.tolist() == common_dates[fold], f"Date mismatch: {cell_key}")
        y = part.Actual.to_numpy(int)
        require(np.array_equal(y, expected_frame.loc[part.Date, f"Label{label}"].to_numpy(int)),
                f"Label mismatch: {cell_key}")
        pred = part.Prediction.to_numpy(int)
        probability = part.Probability.to_numpy(float)
        require(np.isin(pred, [0, 1]).all() and np.isfinite(probability).all()
                and ((probability >= 0) & (probability <= 1)).all(), "Invalid prediction")
        require(np.array_equal(pred, (probability >= threshold).astype(int)),
                f"Threshold mismatch: {cell_key}")
        scores[cell_key] = ba(y, pred)

    asset_rows = []
    for fold in sorted(specs):
        for model in models:
            for label in labels:
                for asset in assets:
                    b0, n0, n1 = scores[(fold, model, label, asset, "M0")]
                    b1, check0, check1 = scores[(fold, model, label, asset, "M1")]
                    require((n0, n1) == (check0, check1), "M0/M1 class counts differ")
                    spec = specs[fold]
                    asset_rows.append({"ReportingSet": "additional22", "Period": "development",
                                       "Representation": "main", "Fold": fold, "Model": model,
                                       "Label": label, "Asset": asset, "Rows": n0 + n1,
                                       "Class0Rows": n0, "Class1Rows": n1,
                                       "StartDate": spec["test_start"], "EndDate": spec["test_end"],
                                       "M0BA_pct": 100 * b0, "M1BA_pct": 100 * b1,
                                       "DeltaBA_pp": 100 * (b1 - b0)})
    detail = pd.DataFrame(asset_rows)
    require(len(detail) == 440, "Expected 440 paired asset-fold effects")
    summary_rows = []
    for fold in sorted(specs):
        for model in models:
            for label in labels:
                part = detail.loc[detail.Fold.eq(fold) & detail.Model.eq(model) & detail.Label.eq(label)]
                require(len(part) == part.Asset.nunique() == 22 and set(part.Asset) == set(assets),
                        "Each fold summary must contain every additional asset exactly once")
                summary_rows.append({"ReportingSet": "additional22", "Period": "development",
                                     "Representation": "main", "Fold": fold, "Model": model,
                                     "Label": label, "StockCount": 22, "RowsPerAsset": 250,
                                     "StartDate": specs[fold]["test_start"],
                                     "EndDate": specs[fold]["test_end"],
                                     "M0BA_pct": float(part.M0BA_pct.mean()),
                                     "M1BA_pct": float(part.M1BA_pct.mean()),
                                     "DeltaBA_pp": float(part.DeltaBA_pp.mean())})
    summary = pd.DataFrame(summary_rows)
    require(len(summary) == 20, "Expected 20 fold/model/label summaries")

    # Reconcile the original estimand separately; do not substitute a fold mean.
    original_effects = pd.read_csv(original_effects_path, float_precision="round_trip")
    reconciliations = []
    for model in models:
        for label in labels:
            asset_effects = []
            for asset in assets:
                values = []
                for inp in inputs:
                    part = selected.loc[selected.Asset.eq(asset) & selected.Model.eq(model)
                                        & selected.Label.eq(label) & selected.Input.eq(inp)].sort_values("Date")
                    require(len(part) == 1250, "Original development calendar is not 1250 dates")
                    values.append(ba(part.Actual.to_numpy(int), part.Prediction.to_numpy(int))[0])
                asset_effects.append(values[1] - values[0])
            pooled = float(np.mean(asset_effects))
            old = original_effects.loc[original_effects.ReportingSet.eq("additional22")
                                      & original_effects.Period.eq("development")
                                      & original_effects.Representation.eq("main")
                                      & original_effects.Model.eq(model) & original_effects.Label.eq(label)
                                      & original_effects.Effect.eq("increment") & original_effects.BlockLength.eq(20)]
            require(len(old) == 1, "Original primary effect is not unique")
            saved = float(old.Estimate.iloc[0])
            require(abs(pooled - saved) < 1e-12, "Original pooled-OOF estimate did not reconcile")
            fold_mean = float(summary.loc[summary.Model.eq(model) & summary.Label.eq(label), "DeltaBA_pp"].mean())
            reconciliations.append({"Model": model, "Label": label,
                                    "pooled_OOF_DeltaBA_pp": 100 * pooled,
                                    "saved_primary_DeltaBA_pp": 100 * saved,
                                    "simple_mean_of_fold_DeltaBA_pp": fold_mean,
                                    "absolute_error_vs_saved_BA_units": abs(pooled - saved)})

    detail.to_csv(HERE / "fold_asset_increments.csv", index=False, float_format="%.17g")
    summary.to_csv(HERE / "fold_mean_increments.csv", index=False, float_format="%.17g")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25), sharex=True, sharey=True)
    panels = [("L1", "LR"), ("L1", "XGBoost"), ("L2", "LR"), ("L2", "XGBoost")]
    colors, markers = {"LR": "#0072B2", "XGBoost": "#D55E00"}, {"LR": "o", "XGBoost": "s"}
    for letter, ax, (label, model) in zip("abcd", axes.ravel(), panels):
        part = summary.loc[summary.Label.eq(label) & summary.Model.eq(model)].sort_values("Fold")
        x, y = part.Fold.to_numpy(), part.DeltaBA_pp.to_numpy()
        ax.axhline(0, color="#4A4A4A", linewidth=.9, zorder=1)
        ax.plot(x, y, color=colors[model], marker=markers[model], linewidth=1.45,
                markersize=4.8, markeredgewidth=.65, markeredgecolor="white", zorder=3)
        for xi, yi in zip(x, y):
            offset, vertical = ((0, -8), "top") if -1.4 <= yi < 0 else ((0, 7), "bottom")
            ax.annotate(f"{yi:+.3f}", (xi, yi), xytext=offset, textcoords="offset points",
                        ha="center", va=vertical, fontsize=7.5, color="#222222",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": .15})
        ax.set_title(f"({letter}) {label} - {model}", loc="left", pad=10)
        ax.set_xlim(.65, 5.35)
        ax.set_ylim(-2.2, 3.25)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_yticks([-2, -1, 0, 1, 2, 3])
        ax.grid(axis="y", linewidth=.45, color="#DDDDDD", zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_linewidth(.65)
            ax.spines[spine].set_color("#777777")
        ax.tick_params(width=.65, length=3)
    fig.subplots_adjust(left=.10, right=.985, bottom=.16, top=.93, hspace=.40, wspace=.15)
    fig.supxlabel("Development fold", y=.08, fontsize=9.5)
    fig.supylabel("Mean BA(M1) - BA(M0) (percentage points)", x=.018, fontsize=9.5)
    fig.text(.5, .025, "Additional 22 stocks. Post-hoc descriptive estimates; no intervals or significance tests.",
             ha="center", va="center", fontsize=7.8, color="#444444")
    figure_png, figure_pdf = HERE / "fold_increments.png", HERE / "fold_increments.pdf"
    fig.savefig(figure_png, dpi=600)
    fig.savefig(figure_pdf, metadata={"Title": "Post-hoc development-fold feature increments",
                                     "Subject": "Saved predictions; descriptive estimates without inference",
                                     "Creator": "Matplotlib"})
    plt.close(fig)

    after = {str(p.relative_to(package)): sha256(p) for p in sources}
    require(before == after, "A read-only reference source changed during the diagnostic")
    require(all(sha256(study / relative) == digest for relative, digest in input_hashes.items()),
            "A frozen model-input file changed during the diagnostic")
    exported = [HERE / name for name in ["fold_asset_increments.csv", "fold_mean_increments.csv",
                "fold_increments.png", "fold_increments.pdf", "build_fold_diagnostic.py"]]
    report = {"passed": True, "started_utc": started,
              "completed_utc": datetime.now(timezone.utc).isoformat(),
              "analysis_role": "post-hoc descriptive diagnostic; not the original primary estimand",
              "source_package": str(package), "source_hashes_sha256": before,
              "model_input_hashes_sha256": input_hashes,
              "scope": {"reporting_set": "additional22", "assets": assets,
                        "period": "development", "representation": "main", "folds": [1,2,3,4,5],
                        "models": list(models), "labels": list(labels), "inputs": list(inputs)},
              "coverage": {"original_ledger_rows": len(ledger), "selected_prediction_rows": len(selected),
                           "asset_fold_model_label_input_cells": len(grouped),
                           "paired_asset_effect_cells": len(detail), "aggregate_cells": len(summary),
                           "stocks_per_aggregate_cell": 22, "dates_per_input_cell": 250},
              "checks": {"reference_hashes_match_original_manifests": True,
                         "original_and_selected_row_counts": True, "exact_expected_cell_set": True,
                         "unique_dates_within_cells": True, "dates_match_frozen_fold_calendars": True,
                         "actual_labels_match_frozen_model_inputs": True,
                         "M0_M1_dates_and_outcomes_paired": True, "both_classes_in_every_cell": True,
                         "probabilities_and_threshold_consistent": True,
                         "manual_BA_matches_sklearn": True,
                         "all_22_assets_in_every_fold_summary": True,
                         "original_pooled_OOF_points_reconciled": True,
                         "reference_files_unchanged_after_reading": True},
              "L1_negative_fold_counts": {m: int((summary.loc[summary.Model.eq(m) & summary.Label.eq("L1"), "DeltaBA_pp"] < 0).sum()) for m in models},
              "pooled_OOF_reconciliation": reconciliations,
              "visual": {"layout": "four panels with shared axes and zero line",
                         "figure_size_inches": [7.2,5.25], "png_dpi": 600,
                         "pdf_vector_output": True, "confidence_intervals": False,
                         "significance_markers": False, "visual_review": "pending"},
              "new_model_fits": 0, "bootstrap_runs": 0, "hypothesis_tests": 0,
              "limitations": ["Folds are not independent replications.",
                              "No fold-specific inference or new stability test was performed.",
                              "Mean of fold BA increments differs from the concatenated-OOF primary estimand.",
                              "Original main L2 uses the constant M0; this is not the new L2 S-control analysis."],
              "outputs": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in exported}}
    (HERE / "fold_diagnostic_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(summary[["Fold","Model","Label","DeltaBA_pp"]].to_string(index=False))
    print(json.dumps({"passed": True, "input_cells": len(grouped), "paired_cells": len(detail),
                      "aggregate_cells": len(summary), "output_directory": str(HERE)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
