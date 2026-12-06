#!/usr/bin/env python3
"""Compare archived and locally reproduced predictions/statistics without fitting.

Only the Python standard library is needed. Prediction ledgers are indexed in a
temporary SQLite database so comparisons are independent of row order and do not
hold two half-million-row CSV files in memory. A non-strict comparison reports
cross-platform refit differences without declaring a failed experiment; --strict
requires agreement within the stated absolute tolerance (default 1e-12).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile

LEDGER_KEYS = ("Asset", "Period", "Fold", "Label", "Model", "Representation", "Input", "Date")
LEDGER_REQUIRED = (*LEDGER_KEYS, "Actual", "Probability", "Prediction")
STATISTICS_KEYS = {
    "asset_scores.csv": ("Asset", "Period", "Representation", "Model", "Label", "Input"),
    "aggregate_scores.csv": ("ReportingSet", "Period", "Representation", "Model", "Label", "Input"),
    "context_scores.csv": ("Asset", "Period", "Label", "Model"),
    "asset_effects.csv": ("Asset", "Period", "Representation", "Model", "Label", "Effect", "BlockLength"),
    "aggregate_effects.csv": ("ReportingSet", "Period", "Representation", "Model", "Label", "Effect", "BlockLength"),
    "fold_scores.csv": ("Asset", "Period", "Fold", "Representation", "Model", "Label", "Input"),
    "fold_effects.csv": ("Asset", "Period", "Fold", "Representation", "Model", "Label", "Effect"),
}


def _reader(stream, path, required):
    reader = csv.DictReader(stream)
    fields = reader.fieldnames
    if not fields or len(fields) != len(set(fields)):
        raise ValueError(f"Missing or duplicate CSV header in {path}")
    missing = set(required) - set(fields)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    return reader, fields


def _clean_row(row, path, line):
    if None in row or any(value is None for value in row.values()):
        raise ValueError(f"Malformed CSV row in {path}, line {line}")
    return {key: value.strip() for key, value in row.items()}


def _key(row, fields):
    values = []
    for field in fields:
        value = row[field]
        if not value:
            raise ValueError(f"Empty identity field {field}")
        if field in ("Fold", "BlockLength"):
            number = float(value)
            if not math.isfinite(number) or number != int(number):
                raise ValueError(f"Invalid integer identity field {field}: {value}")
            value = str(int(number))
        values.append(value)
    return tuple(values)


def _binary(value, path, line):
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"Invalid class value in {path}, line {line}: {value}") from error
    if number not in (0.0, 1.0):
        raise ValueError(f"Non-binary class value in {path}, line {line}: {value}")
    return int(number)


def _load_ledger(connection, table, path):
    connection.execute(f"CREATE TABLE {table} (identity TEXT PRIMARY KEY, label INTEGER, predicted INTEGER, probability REAL)")
    count, duplicate_count, duplicates = 0, 0, []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader, fields = _reader(stream, path, LEDGER_REQUIRED)
        batch = []
        for line, original in enumerate(reader, 2):
            row = _clean_row(original, path, line)
            identity = _key(row, LEDGER_KEYS)
            try:
                probability = float(row["Probability"])
            except ValueError as error:
                raise ValueError(f"Invalid probability in {path}, line {line}") from error
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(f"Out-of-range probability in {path}, line {line}")
            batch.append((json.dumps(identity, separators=(",", ":")),
                          _binary(row["Actual"], path, line),
                          _binary(row["Prediction"], path, line), probability))
            count += 1
            if len(batch) == 10000:
                duplicate_count += _insert_batch(connection, table, batch, duplicates)
                batch.clear()
        if batch:
            duplicate_count += _insert_batch(connection, table, batch, duplicates)
    connection.commit()
    if not count:
        raise ValueError(f"Empty prediction ledger: {path}")
    return {"rows": count, "unique_keys": count - duplicate_count,
            "duplicate_keys": duplicate_count, "duplicate_key_examples": duplicates,
            "columns": fields}


def _insert_batch(connection, table, batch, examples):
    """Count duplicates while preserving the first row for useful diagnostics."""
    before = connection.total_changes
    connection.executemany(f"INSERT OR IGNORE INTO {table} VALUES (?, ?, ?, ?)", batch)
    inserted = connection.total_changes - before
    duplicate_count = len(batch) - inserted
    # Count is exact; examples are optional and bounded. Avoid per-row SQL in
    # the normal (no duplicates) path.
    if duplicate_count and len(examples) < 5:
        seen = set()
        for identity, *_ in batch:
            if identity in seen and len(examples) < 5:
                examples.append(json.loads(identity))
            seen.add(identity)
    return duplicate_count


def compare_ledger(reference_path, actual_path, tolerance):
    reference_path, actual_path = Path(reference_path), Path(actual_path)
    with tempfile.TemporaryDirectory(prefix="stock-ledger-compare-") as temporary:
        connection = sqlite3.connect(str(Path(temporary) / "ledgers.sqlite3"))
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            reference = _load_ledger(connection, "reference_rows", reference_path)
            actual = _load_ledger(connection, "actual_rows", actual_path)
            missing = connection.execute("SELECT COUNT(*) FROM reference_rows r LEFT JOIN actual_rows a USING(identity) WHERE a.identity IS NULL").fetchone()[0]
            extra = connection.execute("SELECT COUNT(*) FROM actual_rows a LEFT JOIN reference_rows r USING(identity) WHERE r.identity IS NULL").fetchone()[0]
            values = connection.execute("""SELECT COUNT(*),
                COALESCE(SUM(r.label != a.label), 0),
                COALESCE(SUM(r.predicted != a.predicted), 0),
                COALESCE(SUM(r.probability != a.probability), 0),
                COALESCE(SUM(ABS(r.probability-a.probability) > ?), 0),
                COALESCE(MAX(ABS(r.probability-a.probability)), 0)
                FROM reference_rows r INNER JOIN actual_rows a USING(identity)""", (tolerance,)).fetchone()
            examples = {}
            for name, query in (
                ("missing", "SELECT r.identity FROM reference_rows r LEFT JOIN actual_rows a USING(identity) WHERE a.identity IS NULL LIMIT 5"),
                ("extra", "SELECT a.identity FROM actual_rows a LEFT JOIN reference_rows r USING(identity) WHERE r.identity IS NULL LIMIT 5"),
                ("changed_classes", "SELECT r.identity FROM reference_rows r JOIN actual_rows a USING(identity) WHERE r.label != a.label OR r.predicted != a.predicted LIMIT 5"),
            ):
                examples[name] = [json.loads(row[0]) for row in connection.execute(query)]
        finally:
            connection.close()
    columns_match = set(reference["columns"]) == set(actual["columns"])
    keys_match = not (missing or extra or reference["duplicate_keys"] or actual["duplicate_keys"])
    return {
        "reference": str(reference_path.resolve()), "actual": str(actual_path.resolve()),
        "reference_rows": reference["rows"], "actual_rows": actual["rows"],
        "reference_unique_keys": reference["unique_keys"], "actual_unique_keys": actual["unique_keys"],
        "reference_duplicate_keys": reference["duplicate_keys"], "actual_duplicate_keys": actual["duplicate_keys"],
        "missing_rows": missing, "extra_rows": extra, "matched_rows": values[0],
        "keys_match": keys_match, "labels_changed_count": values[1],
        "class_predictions_changed_count": values[2], "probability_changed_count": values[3],
        "probability_above_tolerance_count": values[4], "probability_max_absolute_delta": values[5],
        "missing_columns": sorted(set(reference["columns"]) - set(actual["columns"])),
        "extra_columns": sorted(set(actual["columns"]) - set(reference["columns"])),
        "examples": examples,
        "within_tolerance": bool(keys_match and columns_match and values[1] == 0 and values[2] == 0 and values[4] == 0),
    }


def _read_small_table(path, keys):
    rows, duplicates, count = {}, [], 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader, fields = _reader(stream, path, keys)
        for line, original in enumerate(reader, 2):
            row = _clean_row(original, path, line)
            identity = _key(row, keys)
            count += 1
            if identity in rows:
                duplicates.append(identity)
            else:
                rows[identity] = row
    if not count:
        raise ValueError(f"Empty statistics table: {path}")
    return fields, rows, duplicates, count


def _number(value):
    if not value or value.lower() in ("nan", "na", "null", "none"):
        return "missing", None
    try:
        return "number", float(value)
    except ValueError:
        return "text", value


def compare_table(reference_path, actual_path, keys, tolerance):
    reference_path, actual_path = Path(reference_path), Path(actual_path)
    rf, rr, rd, rn = _read_small_table(reference_path, keys)
    af, ar, ad, an = _read_small_table(actual_path, keys)
    missing, extra = set(rr) - set(ar), set(ar) - set(rr)
    columns = {}
    for name in sorted((set(rf) & set(af)) - set(keys)):
        numeric = changes = above = strings = missing_values = nonfinite = 0
        maximum = 0.0
        for identity in set(rr) & set(ar):
            left, right = rr[identity][name], ar[identity][name]
            lk, lv = _number(left)
            rk, rv = _number(right)
            if lk == rk == "missing":
                continue
            if lk == rk == "number":
                numeric += 1
                if lv == rv:
                    continue
                changes += 1
                if not (math.isfinite(lv) and math.isfinite(rv)):
                    nonfinite += 1
                    continue
                delta = abs(lv-rv)
                maximum = max(maximum, delta)
                above += delta > tolerance
            elif "missing" in (lk, rk):
                missing_values += 1
            elif left != right:
                strings += 1
        columns[name] = {
            "numeric_comparisons": numeric, "numeric_exact_change_count": changes,
            "max_absolute_delta": maximum, "numeric_above_tolerance_count": above,
            "nonfinite_mismatch_count": nonfinite, "missing_value_mismatch_count": missing_values,
            "string_difference_count": strings,
        }
    column_difference = set(rf) != set(af)
    values_match = all(not any(c[k] for k in ("numeric_above_tolerance_count", "nonfinite_mismatch_count", "missing_value_mismatch_count", "string_difference_count")) for c in columns.values())
    return {
        "reference": str(reference_path.resolve()), "actual": str(actual_path.resolve()),
        "identity_columns": list(keys), "reference_rows": rn, "actual_rows": an,
        "reference_duplicate_keys": len(rd), "actual_duplicate_keys": len(ad),
        "missing_rows": len(missing), "extra_rows": len(extra),
        "missing_columns": sorted(set(rf)-set(af)), "extra_columns": sorted(set(af)-set(rf)),
        "missing_key_examples": [list(k) for k in sorted(missing)[:5]],
        "extra_key_examples": [list(k) for k in sorted(extra)[:5]], "columns": columns,
        "within_tolerance": bool(not (missing or extra or rd or ad or column_difference) and values_match),
    }


def compare_results(reference_run, actual_run, reference_statistics=None,
                    actual_statistics=None, tolerance=1e-12, label="comparison"):
    """Return a comparison report; invalid/missing inputs raise an exception.

    Statistics paths must either both be provided or both be omitted. Differences
    between valid files are returned as ``within_tolerance=False`` and do not
    raise; callers decide whether a replay or a fresh refit requires exactness.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be a finite nonnegative number")
    reference_run, actual_run = Path(reference_run), Path(actual_run)
    report = {"label": label, "absolute_tolerance": tolerance,
              "comparison_scope": "Saved predictions and numeric statistics; no model fitting or raw-price validation.",
              "ledgers": {}, "statistics": {}}
    for name in ("all_predictions.csv", "context_predictions.csv"):
        rp, ap = reference_run/name, actual_run/name
        if name == "context_predictions.csv" and not rp.exists() and not ap.exists():
            continue
        for path in (rp, ap):
            if not path.is_file():
                raise FileNotFoundError(f"Missing comparison ledger: {path}")
        report["ledgers"][name] = compare_ledger(rp, ap, tolerance)
    if (reference_statistics is None) != (actual_statistics is None):
        raise ValueError("Provide both reference_statistics and actual_statistics, or neither")
    if reference_statistics is not None:
        reference_statistics, actual_statistics = Path(reference_statistics), Path(actual_statistics)
        for directory in (reference_statistics, actual_statistics):
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing statistics directory: {directory}")
        for name, keys in STATISTICS_KEYS.items():
            rp, ap = reference_statistics/name, actual_statistics/name
            if not rp.exists() and not ap.exists():
                continue
            for path in (rp, ap):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing comparison table: {path}")
            report["statistics"][name] = compare_table(rp, ap, keys, tolerance)
        if not report["statistics"]:
            raise ValueError("No supported statistics tables found")
    report["within_tolerance"] = all(item["within_tolerance"] for item in itertools.chain(report["ledgers"].values(), report["statistics"].values()))
    return report


def write_report(report, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--actual-run", type=Path, required=True)
    parser.add_argument("--reference-statistics", type=Path)
    parser.add_argument("--actual-statistics", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="JSON report path outside the input directories")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--label", default="comparison")
    args = parser.parse_args(argv)
    try:
        output = args.output.resolve()
        inputs = (args.reference_run, args.actual_run, args.reference_statistics, args.actual_statistics)
        if any(directory is not None and output.is_relative_to(directory.resolve()) for directory in inputs):
            raise ValueError("Comparison report must be outside the input directories")
        report = compare_results(args.reference_run, args.actual_run,
                                 args.reference_statistics, args.actual_statistics,
                                 args.tolerance, args.label)
        write_report(report, output)
    except (OSError, ValueError, csv.Error, sqlite3.Error) as error:
        print(json.dumps({"status": "error", "error": type(error).__name__, "message": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps({"label": args.label, "within_tolerance": report["within_tolerance"],
                      "strict": args.strict, "report": str(args.output.resolve())}))
    return 1 if args.strict and not report["within_tolerance"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
