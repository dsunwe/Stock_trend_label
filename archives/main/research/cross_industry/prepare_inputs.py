#!/usr/bin/env python3
"""Prepare audited 25-stock inputs and validate the temporal design; never train.

Primary prices are SourceClose and volumes are provider-delivered Volume from
the normalized snapshot. Feature windows are computed before origin selection.
The independent checks below use scalar loops over the raw observations rather
than the vectorized rolling/shift construction used to produce the files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "newdata" / "normalized"
OUT = HERE / "newdata" / "model_inputs"
VALIDATION = HERE / "newaudit" / "design_validation.json"
FEATURES = ["Daily_Return", "Momentum_5", "EMA8_13_State",
            "Volatility_20", "Drawdown", "Volume_Ratio"]
LABELS = ["LabelL1", "LabelL2"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def date_text(value: object) -> str:
    return pd.Timestamp(value).date().isoformat()


def calendar_hash(dates: pd.Series) -> str:
    return hashlib.sha256("\n".join(dates.dt.strftime("%Y-%m-%d")).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def prepare(source: pd.DataFrame, plan: dict) -> pd.DataFrame:
    frame = source.copy()
    c, v = frame.SourceClose, frame.Volume
    past = c.rolling(5).mean()
    future = sum(c.shift(-offset) for offset in range(1, 6)) / 5
    frame["RawRow"] = np.arange(len(frame), dtype=int)
    frame["S"] = c / past - 1
    frame["S_L2"] = 0.0
    frame["Daily_Return"] = c.pct_change(fill_method=None)
    frame["Momentum_5"] = c.pct_change(5, fill_method=None)
    frame["EMA8_13_State"] = (c.ewm(span=8, adjust=False).mean() >
                               c.ewm(span=13, adjust=False).mean()).astype(int)
    frame["Volatility_20"] = frame.Daily_Return.rolling(20).std(ddof=1)
    frame["Drawdown"] = c / c.cummax() - 1
    frame["Volume_Ratio"] = v / v.rolling(10).mean()
    frame["LabelL1"] = np.where(future.notna() & past.notna(), (future > past).astype(int), np.nan)
    frame["LabelL2"] = np.where(future.notna(), (future > c).astype(int), np.nan)
    frame["ActualLabelEnd"] = frame.Date.shift(-5)
    frame["AdministrativeEnd"] = frame.Date.shift(-6)
    design = plan["calendar_design"]
    # Select a fixed date range, never select away a bad feature or missing label.
    frame = frame.loc[frame.Date.between(design["warmup_origin_start"],
                                        design["retrospective_audit_origins"][1])].copy()
    frame = frame.reset_index(drop=True)
    frame["OriginIndex"] = np.arange(len(frame), dtype=int)
    cutoff = pd.Timestamp(design["retrospective_audit_origins"][0])
    frame["Phase"] = np.where(frame.AdministrativeEnd < cutoff, "development",
                               np.where(frame.Date >= cutoff, "retrospective_audit", "boundary_purge"))
    required = ["S", "S_L2", *FEATURES, *LABELS, "SourceClose", "Volume"]
    if not np.isfinite(frame[required].to_numpy(float)).all():
        raise AssertionError("Nonfinite model input or target; fixed origins must not be silently dropped")
    if frame[["ActualLabelEnd", "AdministrativeEnd"]].isna().any().any():
        raise AssertionError("Incomplete target endpoint")
    frame[LABELS] = frame[LABELS].astype(int)
    return frame[["OriginIndex", "RawRow", "Date", "Phase", "SourceClose", "Volume",
                  "S", "S_L2", *FEATURES, *LABELS, "ActualLabelEnd", "AdministrativeEnd"]]


def independent_reconstruction(source: pd.DataFrame, frame: pd.DataFrame) -> dict:
    close = source.SourceClose.astype(float).tolist()
    volume = source.Volume.astype(float).tolist()
    dates = source.Date.tolist()
    returns = [None] + [close[i] / close[i-1] - 1 for i in range(1, len(close))]
    ema8, ema13, running_max = close[0], close[0], close[0]
    ema_states, drawdowns = [], []
    for i, price in enumerate(close):
        if i:
            ema8 = (2 / 9) * price + (1 - 2 / 9) * ema8
            ema13 = (2 / 14) * price + (1 - 2 / 14) * ema13
        running_max = max(running_max, price)
        ema_states.append(int(ema8 > ema13))
        drawdowns.append(price / running_max - 1)
    errors = {k: 0.0 for k in ["S", *FEATURES]}
    label_mismatches = 0
    endpoint_mismatches = 0
    for row in frame.itertuples(index=False):
        i = int(row.RawRow)
        past = math.fsum(close[i-4:i+1]) / 5
        future = math.fsum(close[i+1:i+6]) / 5
        expected = {"S": close[i] / past - 1,
                    "Daily_Return": returns[i],
                    "Momentum_5": close[i] / close[i-5] - 1,
                    "EMA8_13_State": ema_states[i],
                    "Volatility_20": statistics.stdev(returns[i-19:i+1]),
                    "Drawdown": drawdowns[i],
                    "Volume_Ratio": volume[i] / (math.fsum(volume[i-9:i+1]) / 10)}
        for name, value in expected.items():
            actual = float(getattr(row, name))
            errors[name] = max(errors[name], abs(actual - value))
            if not math.isclose(actual, value, rel_tol=1e-11, abs_tol=1e-12):
                raise AssertionError(f"Independent {name} reconstruction mismatch at {row.Date}")
        label_mismatches += int(row.LabelL1 != int(future > past))
        label_mismatches += int(row.LabelL2 != int(future > close[i]))
        endpoint_mismatches += int(row.ActualLabelEnd != dates[i+5])
        endpoint_mismatches += int(row.AdministrativeEnd != dates[i+6])
        if row.S_L2 != 0.0:
            raise AssertionError("L2 known additive price component is not zero")
    if label_mismatches or endpoint_mismatches:
        raise AssertionError(f"Independent outcome/endpoints mismatch: {label_mismatches}, {endpoint_mismatches}")
    return {"rows": len(frame), "labels_compared": 2 * len(frame),
            "label_mismatches": label_mismatches, "endpoint_mismatches": endpoint_mismatches,
            "feature_max_absolute_errors": errors}


def split_record(frame: pd.DataFrame, train: np.ndarray, test: np.ndarray, name: str) -> dict:
    tr, te = frame.iloc[train], frame.iloc[test]
    if not len(tr) or not len(te) or np.intersect1d(train, test).size:
        raise AssertionError(f"Invalid partition {name}")
    if not tr.AdministrativeEnd.max() < te.Date.min():
        raise AssertionError(f"Administrative label endpoint overlaps validation/test in {name}")
    if not tr.ActualLabelEnd.max() < te.Date.min():
        raise AssertionError(f"Actual label endpoint overlaps validation/test in {name}")
    return {"split": name, "train_start": date_text(tr.Date.iloc[0]),
            "train_end": date_text(tr.Date.iloc[-1]), "train_rows": len(tr),
            "test_start": date_text(te.Date.iloc[0]), "test_end": date_text(te.Date.iloc[-1]),
            "test_rows": len(te), "max_train_actual_label_end": date_text(tr.ActualLabelEnd.max()),
            "max_train_administrative_end": date_text(tr.AdministrativeEnd.max()),
            "train_date_sha256": calendar_hash(tr.Date), "test_date_sha256": calendar_hash(te.Date),
            "train_origin_indices": train.tolist(), "test_origin_indices": test.tolist()}


def build_splits(frame: pd.DataFrame, plan: dict) -> list[dict]:
    design = plan["calendar_design"]
    records = []
    dev = np.flatnonzero(frame.Phase.eq("development"))
    audit = np.flatnonzero(frame.Phase.eq("retrospective_audit"))
    if len(dev) != design["development_expected_rows"] or len(audit) != design["retrospective_audit_expected_rows"]:
        raise AssertionError("Development or audit count differs from fixed design")
    specs = [dict(f, period="development_oof") for f in design["outer_folds"]]
    specs += [{"fold": 0, "period": "retrospective_audit",
               "train_start": design["development_origins"][0], "train_end": design["development_origins"][1],
               "train_rows": len(dev), "test_start": design["retrospective_audit_origins"][0],
               "test_end": design["retrospective_audit_origins"][1], "test_rows": len(audit)}]
    for spec in specs:
        train = np.flatnonzero(frame.Date.between(spec["train_start"], spec["train_end"]))
        test = np.flatnonzero(frame.Date.between(spec["test_start"], spec["test_end"]))
        record = split_record(frame, train, test, f"{spec['period']}/{spec['fold']}")
        for key in ["train_start", "train_end", "train_rows", "test_start", "test_end", "test_rows"]:
            if record[key] != spec[key]:
                raise AssertionError(f"Explicit outer date/count mismatch: {key}")
        record.update({"period": spec["period"], "outer_fold": spec["fold"]})
        inner = design["inner_splits"]
        nfolds, size, gap = inner["n_splits"], inner["test_size"], inner["gap"]
        record["inner_splits"] = []
        for fold, start in enumerate(range(len(train) - nfolds * size, len(train), size), 1):
            inner_train, validation = train[:start-gap], train[start:start+size]
            if start - gap <= 0 or len(validation) != size:
                raise AssertionError("Inner forward split too short")
            record["inner_splits"].append(split_record(frame, inner_train, validation,
                                                       f"{record['split']}/inner/{fold}"))
        records.append(record)
    return records


def class_counts(frame: pd.DataFrame, records: list[dict]) -> list[dict]:
    result = []
    for outer in records:
        for split in [outer, *outer["inner_splits"]]:
            item = {"split": split["split"], "labels": {}}
            for label in LABELS:
                counts = {}
                for phase in ["train", "test"]:
                    y = frame.iloc[split[f"{phase}_origin_indices"]][label].to_numpy(int)
                    count = np.bincount(y, minlength=2)
                    if len(count) != 2 or not np.all(count > 0):
                        raise AssertionError(f"Single-class {phase} split for {label}: {split['split']}")
                    counts[phase] = count.tolist()
                item["labels"][label] = counts
            result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    protocol_path = args.protocol or (HERE / "protocol.json" if (HERE / "protocol.json").exists()
                                      else HERE / "protocol_draft.json")
    plan = json.loads(protocol_path.read_text())
    sample_path = HERE / "sample_manifest.json"
    sample = json.loads(sample_path.read_text())
    independent_path = HERE / "newaudit" / "independent_validation.json"
    independent = json.loads(independent_path.read_text())
    if not independent.get("passed") or independent.get("assets_validated") != 25:
        raise AssertionError("Independent 25-asset raw-data validation must pass first")
    if independent.get("sample_sha256") != sha256(sample_path):
        raise AssertionError("Independent audit is for a different sample manifest")
    audited_assets = {row["symbol"]: row for row in independent["assets"]}
    if set(audited_assets) != set(sample["all_assets"]):
        raise AssertionError("Independent audit asset coverage differs from selected sample")
    for symbol in sample["all_assets"]:
        if sha256(DATA / f"{symbol}.csv") != audited_assets[symbol]["normalized_sha256"]:
            raise AssertionError(f"{symbol}: normalized input changed after independent data audit")
    inputs = [sample_path, protocol_path, independent_path, Path(__file__)] + [DATA / f"{s}.csv" for s in sample["all_assets"]]
    initial_hashes = {str(p.relative_to(HERE)): sha256(p) for p in inputs}
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "status": "Input preparation and temporal validation only; no model fitting or predictive scores",
              "protocol_file": protocol_path.name, "source_sha256": initial_hashes,
              "runtime": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
              "feature_initialization": {"raw_start": plan["data"]["raw_start"],
                  "ema": "adjust=False from first SourceClose at raw_start",
                  "drawdown": "expanding maximum from the same raw_start for every asset",
                  "price": "SourceClose", "volume": "Provider-delivered Volume; no extra adjustment"},
              "assets": [], "passed": False}
    OUT.mkdir(parents=True, exist_ok=True)
    reference_dates, reference_origins, records = None, None, None
    for symbol in sample["all_assets"]:
        source = pd.read_csv(DATA / f"{symbol}.csv", parse_dates=["Date"])
        if len(source) != 2513 or source.Date.duplicated().any() or not source.Date.is_monotonic_increasing:
            raise AssertionError(f"{symbol}: bad raw calendar")
        if date_text(source.Date.iloc[0]) != plan["data"]["raw_start"] or date_text(source.Date.iloc[-1]) != plan["data"]["raw_end_inclusive"]:
            raise AssertionError(f"{symbol}: raw boundary mismatch")
        if not np.isfinite(source[["SourceClose", "Volume"]]).all().all() or not (source[["SourceClose", "Volume"]] > 0).all().all():
            raise AssertionError(f"{symbol}: nonpositive/nonfinite source price or volume")
        if reference_dates is None:
            reference_dates = source.Date.copy()
        elif not source.Date.equals(reference_dates):
            raise AssertionError(f"{symbol}: raw calendar not common")
        frame = prepare(source, plan)
        if len(frame) != 2457 or frame.Phase.value_counts().to_dict() != {"development": 2045, "retrospective_audit": 406, "boundary_purge": 6}:
            raise AssertionError(f"{symbol}: origin rows missing or shifted")
        if reference_origins is None:
            reference_origins = frame[["Date", "Phase", "ActualLabelEnd", "AdministrativeEnd"]].copy()
            records = build_splits(frame, plan)
        elif not frame[["Date", "Phase", "ActualLabelEnd", "AdministrativeEnd"]].equals(reference_origins):
            raise AssertionError(f"{symbol}: model origin calendar mismatch")
        reconstruction = independent_reconstruction(source, frame)
        split_classes = class_counts(frame, records)
        if not frame.EMA8_13_State.isin([0, 1]).all() or not frame.Drawdown.le(0).all() or not frame.Drawdown.gt(-1).all() or not frame.Volatility_20.ge(0).all() or not frame.Volume_Ratio.gt(0).all():
            raise AssertionError(f"{symbol}: invalid feature range")
        path = OUT / f"{symbol}.csv"
        frame.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.17g")
        replay = pd.read_csv(path, parse_dates=["Date", "ActualLabelEnd", "AdministrativeEnd"], float_precision="round_trip")
        if not np.array_equal(frame[["S", "S_L2", *FEATURES, *LABELS]].to_numpy(), replay[["S", "S_L2", *FEATURES, *LABELS]].to_numpy()):
            raise AssertionError(f"{symbol}: serialized numeric model inputs do not round-trip")
        report["assets"].append({"asset": symbol, "raw_rows": len(source), "origin_rows": len(frame),
            "origin_date_sha256": calendar_hash(frame.Date), "phase_counts": frame.Phase.value_counts().to_dict(),
            "boundary_purge_dates": frame.loc[frame.Phase.eq("boundary_purge"), "Date"].dt.strftime("%Y-%m-%d").tolist(),
            "independent_reconstruction": reconstruction,
            "feature_ranges": {k: {"min": float(frame[k].min()), "max": float(frame[k].max())} for k in ["S", *FEATURES]},
            "split_class_counts": split_classes, "output_file": str(path.relative_to(HERE)), "output_sha256": sha256(path)})
    if initial_hashes != {str(p.relative_to(HERE)): sha256(p) for p in inputs}:
        raise AssertionError("Source, sample, audit, protocol or preparation script changed during run")
    report["split_definitions"] = records
    report.update({"passed": True, "failed": 0, "assets_validated": len(report["assets"]),
        "origin_rows_validated": sum(a["origin_rows"] for a in report["assets"]),
        "independent_label_comparisons": sum(a["independent_reconstruction"]["labels_compared"] for a in report["assets"]),
        "unique_outer_splits": len(records), "unique_inner_splits": sum(len(r["inner_splits"]) for r in records),
        "asset_label_split_checks": len(report["assets"]) * 2 * sum(1 + len(r["inner_splits"]) for r in records),
        "labels_mismatched": 0, "endpoint_violations": 0, "missing_or_dropped_origin_rows": 0})
    write_json(VALIDATION, report)
    print(json.dumps({k: report[k] for k in ["passed", "failed", "assets_validated", "origin_rows_validated",
                                          "independent_label_comparisons", "unique_outer_splits", "unique_inner_splits",
                                          "asset_label_split_checks", "labels_mismatched", "endpoint_violations"]}))


if __name__ == "__main__":
    main()
