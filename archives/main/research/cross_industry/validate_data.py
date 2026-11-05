"""Independent, offline raw-snapshot validation for the fixed 25-stock sample.

This validator deliberately does not import the downloader. It reconstructs
every normalized field from the provider response and checks dates against an
independent exchange calendar. Corporate-action diagnostics are evidence about
consistency, not a substitute for external verification of source semantics.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import exchange_calendars


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "newdata"
OUT = HERE / "newaudit" / "independent_validation.json"
TZ = ZoneInfo("America/New_York")
START, END = "2016-07-22", "2026-07-22"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def market_date(stamp: int | float) -> str:
    return datetime.fromtimestamp(stamp, tz=TZ).date().isoformat()


def main() -> None:
    sample = json.loads((HERE / "sample_manifest.json").read_text())
    calendar = exchange_calendars.get_calendar("XNYS", start=START, end=END)
    sessions = [x.date().isoformat() for x in calendar.sessions_in_range(START, END)]
    checks: list[dict] = []
    assets: list[dict] = []

    def check(name: str, ok: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    check("sample_unique_25", len(sample["all_assets"]) == len(set(sample["all_assets"])) == 25)
    check("calendar_2513", len(sessions) == 2513)
    check("special_closures", "2018-12-05" not in sessions and "2025-01-09" not in sessions)
    for symbol in sample["all_assets"]:
        source = DATA / "source_json" / f"{symbol}.json"
        normalized = DATA / "normalized" / f"{symbol}.csv"
        required = [source, normalized, DATA / "source_json" / f"{symbol}.metadata.json",
                    HERE / "newaudit" / f"{symbol}.provenance.json"]
        if not all(p.is_file() for p in required):
            check(f"{symbol}:files_present", False, [str(p) for p in required if not p.is_file()])
            continue
        meta = json.loads(required[2].read_text())
        prov = json.loads(required[3].read_text())
        payload = json.loads(source.read_text())
        response = payload["chart"]["result"][0]
        check(f"{symbol}:source_hash", digest(source) == meta["sha256"] == prov["sha256"])
        check(f"{symbol}:normalized_hash", digest(normalized) == prov["normalized_sha256"])
        check(f"{symbol}:identity_currency_timezone",
              response["meta"]["symbol"] == symbol and response["meta"]["currency"] == "USD"
              and response["meta"]["exchangeTimezoneName"] == "America/New_York")
        first = response["meta"].get("firstTradeDate")
        check(f"{symbol}:listing_predates_window", isinstance(first, (int, float))
              and math.isfinite(first) and market_date(first) <= START,
              market_date(first) if isinstance(first, (int, float)) else None)
        stamps = response["timestamp"]
        days = [market_date(t) for t in stamps]
        check(f"{symbol}:independent_exchange_calendar", days == sessions,
              {"rows": len(days), "missing": sorted(set(sessions)-set(days)),
               "extra": sorted(set(days)-set(sessions)), "duplicates": len(days)-len(set(days))})
        rows = list(csv.DictReader(normalized.open()))
        check(f"{symbol}:normalized_date_order", [r["Date"] for r in rows] == days)
        if len(rows) != len(stamps):
            check(f"{symbol}:row_count", False, {"raw": len(stamps), "normalized": len(rows)})
            continue
        quote = response["indicators"]["quote"][0]
        adjusted = response["indicators"]["adjclose"][0]["adjclose"]
        check(f"{symbol}:arrays_aligned", all(len(quote[k]) == len(stamps) for k in
              ("open", "high", "low", "close", "volume")) and len(adjusted) == len(stamps))
        div: dict[str, float] = {}
        splits: dict[str, float] = {}
        raw_events = []
        for kind, values in response.get("events", {}).items():
            for key, event in values.items():
                day = market_date(int(event.get("date", key)))
                raw_events.append((kind, day, event))
                if kind == "dividends":
                    div[day] = div.get(day, 0) + float(event["amount"])
                elif kind == "splits":
                    splits[day] = splits.get(day, 1) * (float(event["numerator"])/float(event["denominator"]))
        recorded_events = json.loads((DATA / "source_json" / f"{symbol}.events.json").read_text())
        check(f"{symbol}:events_preserved", len(raw_events) == len(recorded_events) and all(
            (e["kind"], e["market_date"], e["provider_record"]) in raw_events for e in recorded_events))
        check(f"{symbol}:event_dates_are_sessions", all(d in set(sessions) for _,d,_ in raw_events))
        max_error = 0.0
        mapping_errors = []
        invalid = []
        ohlc_errors = []
        zero_vol = []
        factors = []
        for i, row in enumerate(rows):
            c = quote["close"][i]
            ac = adjusted[i]
            if c is None or ac is None or c <= 0:
                invalid.append({"date": days[i], "field": "source/adjusted close"})
                continue
            f = ac/c
            factors.append(f)
            expected = {"Timestamp": stamps[i], "SourceOpen": quote["open"][i],
                        "SourceHigh": quote["high"][i], "SourceLow": quote["low"][i],
                        "SourceClose": c, "AdjClose": ac, "Volume": quote["volume"][i],
                        "AdjFactor": f, "Dividend": div.get(days[i], 0), "SplitRatio": splits.get(days[i], 1)}
            for field in ("Open", "High", "Low", "Close"):
                q = quote[field.lower()][i]
                expected["Adjusted" + field] = q*f if q is not None else None
            for field, value in expected.items():
                try:
                    actual = float(row[field])
                    if not math.isfinite(actual) or value is None or not math.isfinite(value):
                        invalid.append({"date": days[i], "field": field})
                        continue
                    error = abs(actual-value)
                    max_error = max(max_error, error)
                    if not math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-12):
                        mapping_errors.append({"date": days[i], "field": field, "error": error})
                except (ValueError, TypeError):
                    invalid.append({"date": days[i], "field": field})
            o,h,l = [quote[k][i] for k in ("open", "high", "low")]
            if all(isinstance(v, (int,float)) and math.isfinite(v) for v in (o,h,l,c)):
                if min(o,h,l,c,ac,f) <= 0 or l > min(o,c)+1e-6 or h < max(o,c)-1e-6:
                    ohlc_errors.append(days[i])
            if quote["volume"][i] == 0:
                zero_vol.append(days[i])
            elif quote["volume"][i] is None or quote["volume"][i] < 0:
                invalid.append({"date": days[i], "field": "Volume"})
        check(f"{symbol}:every_normalized_numeric_field", not mapping_errors,
              {"maximum_absolute_error": max_error, "mismatches": mapping_errors[:20]})
        check(f"{symbol}:finite_and_valid", not invalid, invalid[:20])
        check(f"{symbol}:positive_ohlc_consistent", not ohlc_errors, ohlc_errors[:20])
        split_diagnostics = []
        dividend_diagnostics = []
        unexplained_factor_changes = []
        for i in range(1, len(stamps)):
            day = days[i]
            before, current = quote["close"][i-1], quote["close"][i]
            if day in splits:
                observed = current/before
                ratio = splits[day]
                vol_before = median(quote["volume"][max(0,i-5):i])
                vol_after = median(quote["volume"][i:min(len(stamps),i+5)])
                split_diagnostics.append({"date": day, "split_ratio": ratio,
                    "close_ratio_across_event": observed,
                    "closer_to_continuous_than_unadjusted_split": abs(math.log(observed)) < abs(math.log(observed*ratio)),
                    "median_5day_volume_after_over_before": vol_after/vol_before if vol_before else None})
            if len(factors) == len(stamps):
                step = factors[i]/factors[i-1]
                if day in div:
                    expected_step = 1/(1-div[day]/before)
                    dividend_diagnostics.append({"date": day, "dividend": div[day],
                        "observed_factor_step": step, "expected_factor_step": expected_step,
                        "relative_step_error": abs(step/expected_step-1)})
                elif abs(step-1) > 5e-5:
                    unexplained_factor_changes.append({"date": day, "factor_step": step})
        check(f"{symbol}:split_price_continuity_diagnostic", all(x["closer_to_continuous_than_unadjusted_split"]
              for x in split_diagnostics), split_diagnostics)
        prior = None
        if symbol in sample["original_assets"]:
            old_path = ROOT / "data" / "raw" / f"{symbol}_raw_2016_2026.csv"
            old = {}
            for r in csv.DictReader(old_path.open()):
                d = datetime.strptime(r["Date"], "%m/%d/%Y").date().isoformat()
                old[d] = (float(r["Close/Last"].replace("$", "").replace(",", "")),
                          float(r["Volume"].replace(",", "")))
            price_ratios = [quote["close"][i]/old[d][0] for i,d in enumerate(days)]
            volume_ratios = [quote["volume"][i]/old[d][1] for i,d in enumerate(days) if old[d][1] > 0]
            volume_discrepancies = sorted([
                {"date": d, "new_volume": quote["volume"][i], "old_volume": old[d][1],
                 "relative_difference": quote["volume"][i]/old[d][1]-1}
                for i,d in enumerate(days) if old[d][1] > 0],
                key=lambda x: abs(x["relative_difference"]), reverse=True)
            prior = {"old_sha256": digest(old_path), "matching_dates": len(set(old)&set(days)),
                     "median_new_old_close_ratio": median(price_ratios),
                     "min_new_old_close_ratio": min(price_ratios), "max_new_old_close_ratio": max(price_ratios),
                     "median_new_old_volume_ratio": median(volume_ratios),
                     "min_new_old_volume_ratio": min(volume_ratios), "max_new_old_volume_ratio": max(volume_ratios),
                     "volume_difference_dates_over_1pct": sum(abs(x-1) > .01 for x in volume_ratios),
                     "volume_difference_dates_over_5pct": sum(abs(x-1) > .05 for x in volume_ratios),
                     "largest_volume_discrepancies": volume_discrepancies[:5],
                     "interpretation": "Do not combine old-volume features with newly sourced prices. Snapshot/vendor discrepancies do not establish which record is correct; rebuild all six features consistently for the new experiment."}
        assets.append({"symbol": symbol, "rows": len(rows), "source_sha256": digest(source),
            "normalized_sha256": digest(normalized), "split_diagnostics": split_diagnostics,
            "dividend_diagnostic_count": len(dividend_diagnostics),
            "dividend_factor_max_relative_step_error": max((d["relative_step_error"] for d in dividend_diagnostics), default=0),
            "dividend_factor_errors_over_1e_4": [d for d in dividend_diagnostics if d["relative_step_error"] > 1e-4],
            "non_dividend_factor_changes_over_5e_5": unexplained_factor_changes,
            "zero_volume_dates": zero_vol, "prior_nasdaq_comparison": prior})
    failed = [c for c in checks if not c["pass"]]
    output = {"validated_utc": datetime.now(timezone.utc).isoformat(),
        "validator_sha256": digest(Path(__file__)), "sample_sha256": digest(HERE/"sample_manifest.json"),
        "independent_calendar": {"package": "exchange_calendars", "version": exchange_calendars.__version__,
            "exchange": "XNYS", "start": START, "end": END, "sessions": len(sessions)},
        "passed": not failed and len(assets) == 25, "checks": len(checks), "failures": failed,
        "assets_validated": len(assets), "rows_validated": sum(a["rows"] for a in assets),
        "assets": assets, "check_details": checks,
        "interpretation_limits": [
            "Tests independently confirm raw-response preservation, normalization and calendar consistency, not market-data truth.",
            "Split price continuity is compatible with already split-adjusted prices; it does not fully verify historical volume adjustment.",
            "Dividend-factor diagnostics are cross-field consistency checks using the same vendor; they are not an independent corporate-action source.",
            "No missing quotes were imputed, no outliers were removed and no models were fitted by this validator."
        ]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: output[k] for k in ["passed", "checks", "assets_validated", "rows_validated", "failures"]}))
    if not output["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
