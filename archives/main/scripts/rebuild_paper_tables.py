#!/usr/bin/env python3
"""Build publication CSVs from saved statistics, using only the standard library.

No predictions, fits, bootstrap draws, p-values, or confidence intervals are
generated here. Existing estimates are selected and converted to percent or
percentage-point display units. Run from the package root, for example:
    python scripts/rebuild_paper_tables.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
from pathlib import Path
from statistics import fmean


PERIODS = ("development", "audit")
MODELS = ("LR", "XGBoost")
LABELS = ("L1", "L2")
SETS = ("all25", "original3", "additional22")
BLOCKS = (20, 10, 40)
SOURCE_NAMES = ("aggregate_scores.csv", "aggregate_effects.csv", "context_scores.csv",
                "asset_effects.csv", "asset_scores.csv")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if not fields or not rows:
        raise ValueError(f"Empty source: {path}")
    return fields, rows


def one(rows, **filters):
    found = [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]
    if len(found) != 1:
        raise ValueError(f"Expected one row, got {len(found)}: {filters}")
    return found[0]


def near(a, b, description):
    if not math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Reconciliation failed ({description}): {a} != {b}")


def scaled(value):
    return f"{100.0 * float(value):.3f}"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, fields, rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(text.getvalue(), encoding="utf-8")
    actual_fields, actual_rows = read_csv(path)
    expected_rows = [{k: str(r[k]) for k in fields} for r in rows]
    if actual_fields != fields or actual_rows != expected_rows:
        raise ValueError(f"CSV round-trip verification failed: {path}")
    return {"rows": len(rows), "columns": fields, "sha256": sha(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, default=Path("saved_statistics"))
    parser.add_argument("--output", type=Path, default=Path("tables"))
    parser.add_argument("--study", type=Path, default=Path("research/cross_industry"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = {name: args.statistics / name for name in SOURCE_NAMES}
    loaded = {name: read_csv(path) for name, path in files.items()}
    score_fields, scores = loaded["aggregate_scores.csv"]
    effect_fields, effects = loaded["aggregate_effects.csv"]
    _, context = loaded["context_scores.csv"]
    _, asset_effects = loaded["asset_effects.csv"]
    _, asset_scores = loaded["asset_scores.csv"]
    protocol_path = args.study / "protocol.json"
    sample_path = args.study / "sample_manifest.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    members = {"all25": sample["all_assets"], "original3": sample["original_assets"],
               "additional22": sample["expansion_assets"]}
    if [len(members[k]) for k in SETS] != [25, 3, 22]:
        raise ValueError("Unexpected reporting-set sizes")
    if set(members["original3"]) & set(members["additional22"]):
        raise ValueError("Original and additional sets overlap")
    if set(members["all25"]) != set(members["original3"] + members["additional22"]):
        raise ValueError("Reporting sets do not partition all25")
    if len(sample["sectors"]) != 11:
        raise ValueError("Expected eleven sectors")
    if sorted(a for group in sample["sectors"].values() for a in group) != sorted(members["all25"]):
        raise ValueError("Sector assignment does not match all25 exactly once")

    # Verify that all supplied aggregate BAs are equal-stock means, not pooled
    # stock-day metrics. These are arithmetic reconciliations, not new tests.
    score_checks = 0
    for r in scores:
        group = members[r["ReportingSet"]]
        selected = [one(asset_scores, Asset=a, **{k: r[k] for k in
                    ("Period", "Representation", "Model", "Label", "Input")}) for a in group]
        near(r["BalancedAccuracy"], fmean(float(s["BalancedAccuracy"]) for s in selected),
             "equal-stock aggregate BA")
        if int(r["StockCount"]) != len(group):
            raise ValueError("Aggregate stock count mismatch")
        score_checks += 1

    effect_checks = 0
    raw_fields_checked = 0
    for r in effects:
        filters = {k: r[k] for k in ("ReportingSet", "Period", "Representation", "Model")}
        if r["Effect"] == "increment":
            m0 = one(scores, **filters, Label=r["Label"], Input="M0")
            m1 = one(scores, **filters, Label=r["Label"], Input="M1")
            near(r["Estimate"], float(m1["BalancedAccuracy"]) - float(m0["BalancedAccuracy"]),
                 "aggregate increment vs M1 minus M0")
        else:
            l1 = one(effects, **filters, Effect="increment", Label="L1", BlockLength=r["BlockLength"])
            l2 = one(effects, **filters, Effect="increment", Label="L2", BlockLength=r["BlockLength"])
            near(r["Estimate"], float(l1["Estimate"]) - float(l2["Estimate"]),
                 "saved L1-minus-L2 contrast")
        group_effects = [one(asset_effects, Asset=a, **{k: r[k] for k in
                         ("Period", "Representation", "Model", "Label", "Effect", "BlockLength")})
                         for a in members[r["ReportingSet"]]]
        near(r["Estimate"], fmean(float(s["Estimate"]) for s in group_effects),
             "equal-stock aggregate effect")
        if r["ReportingSet"] != "additional22":
            if r["BootstrapP"] or r["HolmP"] or r["HolmFamilySize"] != "0":
                raise ValueError("Descriptive source unexpectedly has inferential p-values")
        else:
            family = "12" if r["Representation"] == "main" else "4"
            if r["HolmFamilySize"] != family:
                raise ValueError("Unexpected multiplicity family")
            if (float(r["HolmP"]) < .05) != (r["SignificantHolm05"] == "True"):
                raise ValueError("Saved Holm significance flag disagrees with saved p-value")
        effect_checks += 1

    outputs = {}
    def emit(name, fields, rows, expected):
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected} rows, got {len(rows)}")
        outputs[name] = write_csv(args.output / name, fields, rows)

    rows = []
    for sector, assets in sample["sectors"].items():
        original = [a for a in assets if a in members["original3"]]
        additional = [a for a in assets if a in members["additional22"]]
        rows.append({"Sector": sector, "OriginalTickers": "; ".join(original),
                     "AdditionalTickers": "; ".join(additional), "OriginalCount": len(original),
                     "AdditionalCount": len(additional), "TotalCount": len(assets)})
    emit("table_01_sample.csv", list(rows[0]), rows, 11)

    calendar = protocol["calendar_design"]
    rows = [{"Period": "development", "Fold": str(f["fold"]),
             "TrainStart": f["train_start"], "TrainEnd": f["train_end"], "TrainN": f["train_rows"],
             "TestStart": f["test_start"], "TestEnd": f["test_end"], "TestN": f["test_rows"]}
            for f in calendar["outer_folds"]]
    rows.append({"Period": "audit", "Fold": "audit", "TrainStart": calendar["development_origins"][0],
                 "TrainEnd": calendar["development_origins"][1], "TrainN": calendar["development_expected_rows"],
                 "TestStart": calendar["retrospective_audit_origins"][0],
                 "TestEnd": calendar["retrospective_audit_origins"][1],
                 "TestN": calendar["retrospective_audit_expected_rows"]})
    if sum(r["TestN"] for r in rows[:-1]) != 1250:
        raise ValueError("Development OOF row count is not 1250")
    emit("table_02_temporal_folds.csv", list(rows[0]), rows, 6)

    # The saved name is checked explicitly. The run implementation was audited:
    # baselines["KnownComponentRule"] = (test.S.to_numpy() > 0).astype(int).
    rule = "KnownComponentRule"
    if rule not in {r["Model"] for r in context}:
        raise ValueError("The saved contextual rule name is absent")
    if "Predict 1 iff S > 0" not in protocol["contextual_baselines"]["L1_known_component_rule"]:
        raise ValueError("Contextual-rule definition no longer matches S > 0")
    baselines = [("L1", "Close > SMA5 rule (contextual)", rule, "context_scores.csv"),
                 ("L1", "Fitted S-only LR M0", "LR", "aggregate_scores.csv"),
                 ("L1", "Fitted S-only XGBoost M0", "XGBoost", "aggregate_scores.csv"),
                 ("L2", "Constant p_up=0.5 M0 (both algorithms)", "LR;XGBoost", "aggregate_scores.csv")]
    rows = []
    for label, display, model, source in baselines:
        out = {"Label": label, "Baseline": display, "SavedModel": model, "ReportingSet": "all25",
               "StockCount": "25", "Source": source}
        for period, prefix in (("development", "Development"), ("audit", "Audit")):
            if model == rule:
                selected = [one(context, Asset=a, Period=period, Label="L1", Model=rule) for a in members["all25"]]
                value = fmean(float(r["BalancedAccuracy"]) for r in selected)
            else:
                selected_models = MODELS if label == "L2" else (model,)
                matched = [one(scores, ReportingSet="all25", Period=period, Representation="main",
                               Model=m, Label=label, Input="M0") for m in selected_models]
                value = float(matched[0]["BalancedAccuracy"])
                for r in matched:
                    near(r["BalancedAccuracy"], value, "shared L2 constant comparator")
                if label == "L2":
                    near(value, .5, "L2 constant BA")
            out[prefix + "BA_pct"] = scaled(value)
            out[prefix + "BA_raw"] = repr(value)
        rows.append(out)
    emit("table_03_baselines.csv", list(rows[0]), rows, 4)

    def select(rep="main", effect="increment", reporting="additional22", block=20):
        labels = LABELS if rep == "main" and effect == "increment" else (("L1",) if rep == "sensitivity" else ("L1_minus_L2",))
        return [one(effects, ReportingSet=reporting, Period=p, Representation=rep, Model=m,
                    Label=l, Effect=effect, BlockLength=block) for p in PERIODS for m in MODELS for l in labels]

    def display_effect(r):
        out = {k: r[k] for k in ("ReportingSet", "Period", "Representation", "Model", "Label")}
        if r["Effect"] == "increment":
            filters = {k: r[k] for k in ("ReportingSet", "Period", "Representation", "Model", "Label")}
            out.update({"M0BA_pct": scaled(one(scores, **filters, Input="M0")["BalancedAccuracy"]),
                        "M1BA_pct": scaled(one(scores, **filters, Input="M1")["BalancedAccuracy"])})
        out.update({"DeltaBA_pp": scaled(r["Estimate"]), "CI95Low_pp": scaled(r["CILower"]),
                    "CI95High_pp": scaled(r["CIUpper"]), "HolmP": r["HolmP"],
                    "HolmFamilySize": r["HolmFamilySize"], "SignificantHolm05": r["SignificantHolm05"],
                    "BlockLength": r["BlockLength"], "Replicates": r["Replicates"]})
        return out

    primary = select()
    rows = [display_effect(r) for r in primary]
    emit("table_04_primary_increments.csv", list(rows[0]), rows, 8)
    rows = [display_effect(r) for r in select(effect="label_contrast")]
    emit("table_05_label_contrasts.csv", list(rows[0]), rows, 4)
    rows = [display_effect(r) for r in select(rep="sensitivity")]
    emit("table_06_secondary_controls.csv", list(rows[0]), rows, 4)

    def raw_with_display(r):
        nonlocal raw_fields_checked
        out = dict(r)
        out.update({"Estimate_pp": scaled(r["Estimate"]), "CILower_pp": scaled(r["CILower"]),
                    "CIUpper_pp": scaled(r["CIUpper"])})
        filters = {k: r[k] for k in ("ReportingSet", "Period", "Representation", "Model", "Label")}
        for input_name in ("M0", "M1"):
            value = one(scores, **filters, Input=input_name)["BalancedAccuracy"] if r["Effect"] == "increment" else ""
            out[input_name + "BA_raw"] = value
            out[input_name + "BA_pct"] = scaled(value) if value else ""
        for field in effect_fields:
            if out[field] != r[field]:
                raise ValueError("A raw saved effect field was modified")
            raw_fields_checked += 1
        return out

    rows = [raw_with_display(r) for group in SETS for r in select(reporting=group)]
    emit("table_S1_all_reporting_sets.csv", list(rows[0]), rows, 24)
    rows = [raw_with_display(r) for block in BLOCKS for r in
            (select(block=block) + select(effect="label_contrast", block=block) + select(rep="sensitivity", block=block))]
    emit("table_S2_block_sensitivity.csv", list(rows[0]), rows, 48)

    dest = args.output / "table_S3_asset_effects.csv"
    shutil.copyfile(files["asset_effects.csv"], dest)
    if dest.read_bytes() != files["asset_effects.csv"].read_bytes():
        raise ValueError("Asset effect supplement is not byte-for-byte identical")
    fields, rows = read_csv(dest)
    if len(rows) != 1200:
        raise ValueError("Unexpected asset effect row count")
    outputs[dest.name] = {"rows": len(rows), "columns": fields, "sha256": sha(dest)}

    for source_name, output_name in (("aggregate_scores.csv", "table_S4_source_scores.csv"),
                                     ("context_scores.csv", "table_S5_context_scores.csv")):
        dest = args.output / output_name
        shutil.copyfile(files[source_name], dest)
        if dest.read_bytes() != files[source_name].read_bytes():
            raise ValueError(f"Supplement is not byte-for-byte identical: {output_name}")
        fields, rows = loaded[source_name]
        outputs[dest.name] = {"rows": len(rows), "columns": fields, "sha256": sha(dest)}

    expected_significant = {("development", "LR", "L1"), ("development", "XGBoost", "L1")}
    actual_significant = {(r["Period"], r["Model"], r["Label"]) for r in primary if float(r["HolmP"]) < .05}
    if actual_significant != expected_significant:
        raise ValueError("Primary saved Holm results changed; inspect before reusing manuscript")

    sources = {"saved_statistics/" + name: {"sha256": sha(path), "rows": len(loaded[name][1])}
               for name, path in files.items()}
    for name, path in (("protocol.json", protocol_path), ("sample_manifest.json", sample_path)):
        sources["research/cross_industry/" + name] = {"sha256": sha(path)}
    manifest = {"format_version": 1, "generator": "scripts/rebuild_paper_tables.py", "sources": sources,
                "outputs": outputs, "display_units": {"BA_pct": "100 times saved balanced accuracy",
                "pp": "100 times saved BA increment or contrast", "rounding": "3 decimal places; p-values remain saved raw text"},
                "verification": {"aggregate_BA_equal_stock_reconciliations": score_checks,
                "aggregate_effect_score_and_asset_reconciliations": effect_checks,
                "supplementary_raw_effect_cells_exact": raw_fields_checked,
                "S3_byte_identical_to_asset_effects": True, "CSV_round_trip": True,
                "S4_byte_identical_to_aggregate_scores": True,
                "S5_byte_identical_to_context_scores": True,
                "descriptive_p_values_left_blank": True, "rule_source_identifier": rule,
                "rule_definition": "Predict 1 iff S > 0, equivalent to Close > SMA5; ties predict 0",
                "primary_Holm_significant_rows": [list(k) for k in sorted(actual_significant)]},
                "notes": ["All estimates, intervals, and p-values are read from saved CSVs. No fitting, resampling, or statistical testing is performed.",
                "Intervals are pointwise 95% percentile intervals, not simultaneous or multiplicity-adjusted.",
                "Primary additional22 Holm family contains 12 tests across both periods, including four label contrasts; secondary family contains four tests.",
                "Uncertainty is conditional on the fixed selected stocks, trained models, and protocol. Nonsignificance is not equivalence.",
                "Development scores use 1250 OOF origins per stock; the audit is retrospective, with 406 origins per stock.",
                "All25 and original3 summaries, and all per-stock results, are descriptive."]}
    (args.output / "table_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"tables": {name: item["rows"] for name, item in outputs.items()},
                      "verification": manifest["verification"]}, indent=2))


if __name__ == "__main__":
    main()
