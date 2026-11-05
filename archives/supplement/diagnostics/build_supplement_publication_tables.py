#!/usr/bin/env python3
"""Rebuild the three supplementary publication tables from saved summaries.

Usage: python diagnostics/build_supplement_publication_tables.py
No models, bootstrap draws, intervals, p-values or tests are recomputed.
All paths are relative to this script's containing supplement package.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

RUN_FINGERPRINT = "7a98666b2a2fd9b0c2cbd7f76e50f3d72f64d9e73714aad230c4c2def1f84245"
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent
PERIODS = ("development", "audit")
MODELS = ("LR", "XGBoost")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_verified_summaries(run_fingerprint=RUN_FINGERPRINT):
    directory = ROOT / "statistics" / run_fingerprint
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("complete") is not True or metadata.get("synthetic") is not False:
        raise ValueError("A completed, non-synthetic statistics run is required")
    frames = {}
    for name in ("aggregate_effects.csv", "aggregate_scores.csv"):
        path = directory / name
        if sha256(path) != metadata["output_files"][name]["sha256"]:
            raise ValueError(f"Saved summary hash mismatch: {name}")
        with path.open(newline="", encoding="utf-8") as stream:
            frames[name] = list(csv.DictReader(stream))
    return frames["aggregate_effects.csv"], frames["aggregate_scores.csv"]


def one(rows, **criteria):
    selected = [row for row in rows if all(str(row.get(key)) == str(value)
                                          for key, value in criteria.items())]
    if len(selected) != 1:
        raise ValueError(f"Expected one source row: {criteria}; got {len(selected)}")
    return selected[0]


def fixed(value, multiplier=1):
    return f"{float(value) * multiplier:.3f}"


def interval(row):
    return f"[{fixed(row['CILower'], 100)}, {fixed(row['CIUpper'], 100)}]"


def build_tables(run_fingerprint=RUN_FINGERPRINT):
    effects, scores = read_verified_summaries(run_fingerprint)
    effects = [r for r in effects if r["ReportingSet"] == "additional22"]
    scores = [r for r in scores if r["ReportingSet"] == "additional22"]
    if len(effects) != 24 or len(scores) != 8:
        raise ValueError("Incomplete additional22 saved summary matrix")
    for block in (10, 20, 40):
        group = [r for r in effects if int(r["BlockLength"]) == block]
        if len(group) != 8 or len({r["TestID"] for r in group}) != 8:
            raise ValueError("Incomplete eight-test supplementary family")
        if any(int(r["HolmFamilySize"]) != 8 or r["FamilyID"] != "posthoc_L2_S_supplement_8"
               for r in group):
            raise ValueError("Unexpected supplementary family identifier")
    table9 = [["Period", "Model", "S BA %", "S + F BA %", "ΔBA pp", "95% interval", "Holm p"]]
    table10 = [["Period", "Model", "Γ pp", "95% interval", "Holm p"]]
    tableD1 = [["Effect", "Period", "Model", "Estimate pp", "p block 10", "p block 20", "p block 40"]]
    for period in PERIODS:
        label = "Dev" if period == "development" else "Audit"
        for model in MODELS:
            effect = one(effects, Period=period, Model=model, BlockLength=20,
                         Effect="L2_increment_S_control")
            score0 = one(scores, Period=period, Model=model, Label="L2", Input="M0")
            score1 = one(scores, Period=period, Model=model, Label="L2", Input="M1")
            if abs(float(score1["BalancedAccuracy"]) - float(score0["BalancedAccuracy"])
                   - float(effect["Estimate"])) > 1e-12:
                raise ValueError("Saved score difference and saved effect disagree")
            table9.append([label, model, fixed(score0["BalancedAccuracy"], 100),
                           fixed(score1["BalancedAccuracy"], 100), fixed(effect["Estimate"], 100),
                           interval(effect), fixed(effect["HolmP"])])
            contrast = one(effects, Period=period, Model=model, BlockLength=20,
                           Effect="matched_input_L1_minus_L2")
            table10.append([label, model, fixed(contrast["Estimate"], 100),
                            interval(contrast), fixed(contrast["HolmP"])])
    for effect, label in (("L2_increment_S_control", "L2 increment"),
                          ("matched_input_L1_minus_L2", "Matched contrast")):
        for period in PERIODS:
            for model in MODELS:
                rows = [one(effects, Effect=effect, Period=period, Model=model, BlockLength=b)
                        for b in (10, 20, 40)]
                if len({row["Estimate"] for row in rows}) != 1:
                    raise ValueError("Point estimates vary across saved block lengths")
                tableD1.append([label, "Dev" if period == "development" else "Audit", model,
                                fixed(rows[1]["Estimate"], 100),
                                *(fixed(row["HolmP"]) for row in rows)])
    return {"table_09_supplement_L2_increments.csv": table9,
            "table_10_supplement_matched_contrasts.csv": table10,
            "table_D1_supplement_block_sensitivity.csv": tableD1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-fingerprint", default=RUN_FINGERPRINT)
    args = parser.parse_args()
    outputs = []
    for name, rows in build_tables(args.run_fingerprint).items():
        path = OUTPUT / name
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(rows)
        outputs.append({"file": str(path.relative_to(ROOT)), "data_rows": len(rows) - 1,
                        "sha256": sha256(path)})
    print(json.dumps({"source": f"statistics/{args.run_fingerprint}", "outputs": outputs,
                      "new_fits": 0, "new_statistics": False}, indent=2))


if __name__ == "__main__":
    main()
