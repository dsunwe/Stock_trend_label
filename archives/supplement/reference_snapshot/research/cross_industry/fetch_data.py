"""Freeze and structurally audit Yahoo daily snapshots for the fixed 25 assets.

This script does not fit models, fill missing quotes, winsorize prices, repair
corporate actions, or overwrite the earlier Capstone snapshots. Source JSON is
retained byte-for-byte. All derived columns remain explicitly labelled so that
price-basis selection can be finalized before model results are inspected.

Run with the project's research Python environment. A completed source cache is
reused unless --refresh is explicitly requested; refresh creates new snapshots
only after the complete HTTP response has been received.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
from datetime import date, datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
START = date(2016, 7, 22)
END = date(2026, 7, 22)
TZ = ZoneInfo("America/New_York")
DATA = HERE / "newdata"
AUDIT = HERE / "newaudit"
SOURCE = DATA / "source_json"
NORMALIZED = DATA / "normalized"
USER_AGENT = "Mozilla/5.0 (compatible; AcademicHistoricalDataAudit/1.0)"
FIELDS = ["Date", "Timestamp", "SourceOpen", "SourceHigh", "SourceLow", "SourceClose",
          "AdjClose", "Volume", "AdjFactor", "AdjustedOpen", "AdjustedHigh", "AdjustedLow",
          "AdjustedClose", "Dividend", "SplitRatio"]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(value)
    temp.replace(path)


def write_json(path: Path, value: object) -> None:
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def day_of(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, TZ).date().isoformat()


def finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def source_request(symbol: str) -> str:
    # UTC midnight boundaries include the complete final US cash session.
    first = int(datetime.combine(START, datetime.min.time(), timezone.utc).timestamp())
    last = int(datetime.combine(END + timedelta(days=1), datetime.min.time(), timezone.utc).timestamp())
    query = urlencode({"period1": first, "period2": last, "interval": "1d", "events": "div,splits"})
    return f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?{query}"


def obtain(symbol: str, refresh: bool) -> tuple[dict, dict]:
    raw_path = SOURCE / f"{symbol}.json"
    metadata_path = SOURCE / f"{symbol}.metadata.json"
    url = source_request(symbol)
    if raw_path.exists() and metadata_path.exists() and not refresh:
        raw = raw_path.read_bytes()
        meta = json.loads(metadata_path.read_text())
        if meta.get("request_url") != url or meta.get("sha256") != sha256_bytes(raw):
            raise ValueError(f"{symbol}: existing source cache does not match its request or hash")
        meta["cache_reused"] = True
        return json.loads(raw), meta
    errors = []
    for attempt in range(1, 4):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urlopen(request, timeout=45) as response:
                raw = response.read()
                status = response.status
                content_type = response.headers.get("Content-Type")
            payload = json.loads(raw)
            if payload.get("chart", {}).get("error"):
                raise ValueError(str(payload["chart"]["error"]))
            if not payload.get("chart", {}).get("result"):
                raise ValueError("No chart result returned")
            meta = {"symbol": symbol, "request_url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                    "http_status": status, "content_type": content_type, "source_bytes": len(raw),
                    "sha256": sha256_bytes(raw), "attempts": attempt, "earlier_attempt_errors": errors,
                    "cache_reused": False, "source_path": str(raw_path.relative_to(HERE))}
            atomic_bytes(raw_path, raw)
            write_json(metadata_path, meta)
            return payload, meta
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            if attempt < 3:
                time.sleep(attempt)
    raise RuntimeError(f"{symbol}: source retrieval failed after 3 attempts: {errors}")


def normalize(symbol: str, payload: dict, metadata: dict) -> tuple[list[dict], dict]:
    result = payload["chart"]["result"][0]
    meta = result.get("meta", {})
    stamps = result.get("timestamp", [])
    quote = result.get("indicators", {}).get("quote", [{}])[0]
    adjusted = result.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose", [])
    required = [quote.get(k, []) for k in ("open", "high", "low", "close", "volume")] + [adjusted]
    if not stamps or any(len(x) != len(stamps) for x in required):
        raise ValueError(f"{symbol}: missing or inconsistent quote-array lengths")
    events = result.get("events", {})
    dividends = {}
    splits = {}
    event_records = []
    for kind, records in events.items():
        for key, event in records.items():
            stamp = int(event.get("date", key))
            event_day = day_of(stamp)
            event_records.append({"kind": kind, "market_date": event_day, "provider_record": event})
            if kind == "dividends":
                dividends[event_day] = dividends.get(event_day, 0.0) + float(event["amount"])
            elif kind == "splits":
                ratio = float(event["numerator"]) / float(event["denominator"])
                splits[event_day] = splits.get(event_day, 1.0) * ratio
    rows = []
    for i, stamp in enumerate(stamps):
        closing = quote["close"][i]
        adj = adjusted[i]
        factor = adj / closing if finite(adj) and finite(closing) and closing != 0 else None
        row = {"Date": day_of(int(stamp)), "Timestamp": int(stamp), "SourceOpen": quote["open"][i],
               "SourceHigh": quote["high"][i], "SourceLow": quote["low"][i], "SourceClose": closing,
               "AdjClose": adj, "Volume": quote["volume"][i], "AdjFactor": factor,
               "Dividend": dividends.get(day_of(int(stamp)), 0.0), "SplitRatio": splits.get(day_of(int(stamp)), 1.0)}
        for p in ("Open", "High", "Low", "Close"):
            val = row["Source" + p]
            row["Adjusted" + p] = val * factor if finite(val) and finite(factor) else None
        rows.append(row)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    encoded = buffer.getvalue().encode()
    dest = NORMALIZED / f"{symbol}.csv"
    atomic_bytes(dest, encoded)
    events_path = SOURCE / f"{symbol}.events.json"
    write_json(events_path, event_records)
    provenance = {
        **metadata,
        "normalized_path": str(dest.relative_to(HERE)), "normalized_sha256": sha256_bytes(encoded),
        "events_path": str(events_path.relative_to(HERE)), "event_count": len(event_records),
        "source_meta": {k: meta.get(k) for k in ("currency", "symbol", "exchangeName", "fullExchangeName",
                    "instrumentType", "firstTradeDate", "exchangeTimezoneName", "priceHint", "longName", "shortName")},
        "normalization": "Provider arrays copied without imputation, filtering, winsorization or row deletion; New York session dates from timestamps; adjusted OHLC = source OHLC * AdjClose/SourceClose.",
        "source_price_interpretation": "Source OHLC and Volume are retained as delivered. Yahoo describes historical Close as split-adjusted and AdjClose as split/dividend-adjusted. Do not apply stock splits a second time.",
        "derived_ohlc_limit": "Adjusted OHLC is an algebraic rescaling using the daily close adjustment factor, not observed executable historical quotes.",
        "rights_note": "Source prices are retained for the user's private academic analysis; no public redistribution or licensing permission is inferred from API access."
    }
    return rows, provenance


def audit_one(symbol: str, rows: list[dict], provenance: dict, reference_dates: set[str]) -> dict:
    days = [r["Date"] for r in rows]
    numeric_fields = [f for f in FIELDS if f not in {"Date", "Timestamp"}]
    issues = []
    flags = []
    def check(code: str, affected: list, message: str) -> None:
        if affected:
            issues.append({"code": code, "count": len(affected), "examples": affected[:12], "message": message})
    duplicates = sorted({d for d in days if days.count(d) > 1})
    check("duplicate_dates", duplicates, "No duplicate daily dates are allowed.")
    check("out_of_range", [d for d in days if not START.isoformat() <= d <= END.isoformat()], "Dates must be inside the fixed inclusive window.")
    check("nonfinite", [{"date": r["Date"], "field": f} for r in rows for f in numeric_fields if not finite(r[f])], "All price/volume/adjustment/event values must be finite.")
    price_fields = ["Source" + p for p in ("Open", "High", "Low", "Close")] + ["AdjClose", "AdjFactor"]
    check("nonpositive_price", [{"date": r["Date"], "field": f} for r in rows for f in price_fields if finite(r[f]) and r[f] <= 0], "Prices and adjustment factors must be positive.")
    check("negative_volume", [r["Date"] for r in rows if finite(r["Volume"]) and r["Volume"] < 0], "Volume must be non-negative.")
    check("noninteger_volume", [r["Date"] for r in rows if finite(r["Volume"]) and int(r["Volume"]) != r["Volume"]], "Daily volume should be an integer count.")
    inconsistent = []
    for row in rows:
        o,h,l,c = [row["Source" + k] for k in ("Open", "High", "Low", "Close")]
        if all(finite(v) for v in (o,h,l,c)) and (l > min(o,c) + 1e-6 or h < max(o,c) - 1e-6 or l > h + 1e-6):
            inconsistent.append(row["Date"])
    check("ohlc_order", inconsistent, "Low <= Open/Close <= High, allowing 1e-6 numerical tolerance.")
    check("calendar_missing", sorted(reference_dates - set(days)), "Reference calendar is the existing AAPL source snapshot, not an independently verified exchange calendar.")
    check("calendar_extra", sorted(set(days) - reference_dates), "Dates absent from existing AAPL source calendar.")
    if days != sorted(days):
        issues.append({"code": "unsorted_dates", "count": 1, "examples": [], "message": "Provider data were not chronologically ordered; rows were not silently sorted."})
    first_trade = provenance["source_meta"].get("firstTradeDate")
    # Negative UNIX timestamps are valid for long-listed companies before 1970.
    first_trade_day = day_of(int(first_trade)) if finite(first_trade) else None
    if first_trade_day is None or first_trade_day > START.isoformat():
        issues.append({"code": "listing_history", "count": 1, "examples": [first_trade_day], "message": "Provider first-trade metadata is absent or does not predate the intended window; needs manual identity/history verification."})
    if provenance["source_meta"].get("symbol") != symbol:
        issues.append({"code": "symbol_mismatch", "count": 1, "examples": [provenance["source_meta"].get("symbol")], "message": "Requested and returned symbols must agree."})
    if provenance["source_meta"].get("currency") != "USD":
        issues.append({"code": "currency", "count": 1, "examples": [provenance["source_meta"].get("currency")], "message": "Expected USD."})
    if provenance["source_meta"].get("exchangeTimezoneName") != "America/New_York":
        issues.append({"code": "exchange_timezone", "count": 1, "examples": [provenance["source_meta"].get("exchangeTimezoneName")], "message": "Expected America/New_York exchange timezone."})
    zero = [r["Date"] for r in rows if r["Volume"] == 0]
    if zero:
        flags.append({"code": "zero_volume", "count": len(zero), "dates": zero})
    for column in ("SourceClose", "AdjClose"):
        large = []
        for before, now in zip(rows, rows[1:]):
            if finite(before[column]) and finite(now[column]) and before[column] > 0:
                change = now[column]/before[column]-1
                if abs(change) >= 0.30:
                    large.append({"date": now["Date"], "return": change})
        if large:
            flags.append({"code": "absolute_daily_return_ge_30pct", "basis": column, "count": len(large), "observations": large})
    dividends = sum(r["Dividend"] != 0 for r in rows)
    splits = [{"date": r["Date"], "ratio": r["SplitRatio"]} for r in rows if r["SplitRatio"] != 1]
    return {"symbol": symbol, "rows": len(rows), "first_date": min(days) if days else None,
            "last_date": max(days) if days else None, "first_trade_date_metadata": first_trade_day,
            "structural_pass": not issues, "issues": issues, "descriptive_flags": flags,
            "dividend_dates": dividends, "split_events": splits,
            "corporate_action_verification": "Pending independent event/date and price/volume adjustment checks; event presence alone does not prove correct adjustment.",
            "model_ready": False}


def prior_comparison(symbol: str, rows: list[dict]) -> dict | None:
    path = ROOT / "data" / "raw" / f"{symbol}_raw_2016_2026.csv"
    if not path.exists():
        return None
    prior = {}
    for r in csv.DictReader(io.StringIO(path.read_text())):
        day = datetime.strptime(r["Date"], "%m/%d/%Y").date().isoformat()
        prior[day] = float(r["Close/Last"].replace("$", "").replace(",", ""))
    shared = [r for r in rows if r["Date"] in prior and finite(r["SourceClose"]) and prior[r["Date"]] > 0]
    ratios = sorted(r["SourceClose"]/prior[r["Date"]] for r in shared)
    errors = sorted(abs(r["SourceClose"]-prior[r["Date"]]) for r in shared)
    relative = sorted(abs(r["SourceClose"]/prior[r["Date"]]-1) for r in shared)
    def quantile(v: list[float], p: float) -> float | None:
        if not v: return None
        x=(len(v)-1)*p; lo=math.floor(x); hi=math.ceil(x)
        return v[lo] + (v[hi]-v[lo])*(x-lo)
    checkpoints = [shared[i] for i in sorted(set([0, len(shared)//4, len(shared)//2, 3*len(shared)//4, len(shared)-1]))] if shared else []
    return {"symbol": symbol, "prior_path": str(path.relative_to(ROOT)), "prior_sha256": sha256_bytes(path.read_bytes()),
            "shared_dates": len(shared), "new_to_prior_close_ratio_min": min(ratios) if ratios else None,
            "new_to_prior_close_ratio_median": quantile(ratios, .5), "new_to_prior_close_ratio_max": max(ratios) if ratios else None,
            "absolute_price_difference_max": max(errors) if errors else None, "absolute_relative_difference_median": quantile(relative,.5),
            "absolute_relative_difference_99pct": quantile(relative,.99),
            "checkpoints": [{"date": r["Date"], "new_close": r["SourceClose"], "prior_close": prior[r["Date"]], "ratio": r["SourceClose"]/prior[r["Date"]]} for r in checkpoints],
            "interpretation": "Descriptive provider/snapshot comparison only. Differences do not by themselves establish either provider's accuracy or adjustment convention."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sample_path = HERE / "sample_manifest.json"
    sample = json.loads(sample_path.read_text())
    assets = sample["all_assets"]
    if len(assets) != 25 or len(set(assets)) != 25:
        raise ValueError("The approved sample must contain exactly 25 distinct assets")
    ref_path = ROOT / "data" / "raw" / "AAPL_raw_2016_2026.csv"
    reference_dates = {datetime.strptime(r["Date"], "%m/%d/%Y").date().isoformat() for r in csv.DictReader(io.StringIO(ref_path.read_text()))}
    reference_dates = {d for d in reference_dates if START.isoformat() <= d <= END.isoformat()}
    AUDIT.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    write_json(AUDIT / "run_started.json", {"started_utc": started, "assets": assets, "sample_manifest_sha256": sha256_bytes(sample_path.read_bytes()), "start": str(START), "end": str(END), "model_fitting": False})
    def worker(symbol: str) -> tuple[dict, dict, dict | None]:
        payload, metadata = obtain(symbol, args.refresh)
        rows, provenance = normalize(symbol, payload, metadata)
        audit = audit_one(symbol, rows, provenance, reference_dates)
        comparison = prior_comparison(symbol, rows) if symbol in sample["original_assets"] else None
        write_json(AUDIT / f"{symbol}.audit.json", audit)
        write_json(AUDIT / f"{symbol}.provenance.json", provenance)
        return audit, provenance, comparison
    audits = {}; provenance = {}; comparisons = {}; failures = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1,args.workers))) as pool:
        futures = {pool.submit(worker, symbol): symbol for symbol in assets}
        for future in concurrent.futures.as_completed(futures):
            symbol = futures[future]
            try:
                a,p,c = future.result()
                audits[symbol]=a; provenance[symbol]=p
                if c is not None: comparisons[symbol]=c
                print(f"{symbol}: {a['rows']} rows; structural_pass={a['structural_pass']}; dividends={a['dividend_dates']}; splits={len(a['split_events'])}", flush=True)
            except Exception as exc:
                failures[symbol] = f"{type(exc).__name__}: {exc}"
                print(f"{symbol}: FAILED {failures[symbol]}", flush=True)
    all_dates = []
    for symbol in assets:
        if symbol in audits:
            all_dates.append({r["Date"] for r in csv.DictReader((NORMALIZED/f"{symbol}.csv").open())})
    summary = {
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "requested_assets": len(assets), "completed_assets": len(audits), "failed_assets": failures,
        "total_rows": sum(a["rows"] for a in audits.values()),
        "window": {"start_inclusive": str(START), "end_inclusive": str(END), "timezone": str(TZ)},
        "reference_calendar": {"source": str(ref_path.relative_to(ROOT)), "sha256": sha256_bytes(ref_path.read_bytes()), "rows": len(reference_dates), "independent_exchange_calendar": False},
        "common_date_count": len(set.intersection(*all_dates)) if all_dates else 0,
        "union_date_count": len(set.union(*all_dates)) if all_dates else 0,
        "all_calendars_identical": bool(all_dates) and all(d == all_dates[0] for d in all_dates),
        "structural_pass": len(audits)==len(assets) and all(a["structural_pass"] for a in audits.values()),
        "model_ready": False,
        "readiness_reason": "Structural checks alone do not validate corporate-action adjustment, field semantics or final experimental protocol. Independent review is still required before fitting.",
        "no_model_training": True,
        "no_quote_repair_or_imputation": True,
        "assets": [audits[s] for s in assets if s in audits]
    }
    write_json(AUDIT / "data_audit.json", summary)
    write_json(AUDIT / "source_manifest.json", {"assets": [provenance[s] for s in assets if s in provenance],
              "schema": FIELDS, "columns_note": "SourceOHLC is provider-delivered; AdjustedOHLC uses AdjClose/SourceClose. Do not mix bases or duplicate split adjustment.",
              "privacy": "Raw market snapshots are ignored by git and must not be publicly distributed by this script."})
    write_json(AUDIT / "prior_three_comparison.json", [comparisons[s] for s in sample["original_assets"] if s in comparisons])
    print(json.dumps({k: summary[k] for k in ("requested_assets", "completed_assets", "total_rows", "common_date_count", "structural_pass", "model_ready", "failed_assets")}), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
