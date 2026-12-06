"""Placebo features for the redundancy hypothesis.

S, the labels, the calendar and the fitting engine stay real. Only the six features are replaced by a
placebo Z6 that keeps their redundancy with S but carries no information about L1 beyond S:

  * Daily_Return, Momentum_5 and the EMA8/EMA13 spread (whose sign is EMA8_13_State) are regressed on a
    cubic spline of S (knots at the 10/30/50/70/90% quantiles of S). Their three residual series are shifted
    jointly in time by delta sessions (circular, 250 <= delta <= n - 250) and added back to the fitted values.
    The placebo EMA8_13_State is 1 when the placebo spread is positive.
  * Volatility_20, Drawdown and Volume_Ratio, which are nearly unrelated to S, are shifted by the same delta.

A shift of at least 250 sessions keeps every placebo value at least one year away from the label window.
The only exception is Drawdown's running maximum, which can record a new high set inside that window; the
information this carries about L1 is negligible. The construction uses S and the features only, never a label.

Modes (run from the repository root):
    .venv/bin/python posthoc/redundancy_placebo.py --check-reproduction --assets MSFT KO
        refits the real L1(S) and L1(S+F6) tasks and compares them with the archived predictions
    .venv/bin/python posthoc/redundancy_placebo.py --seeds 10 --workers 8
        fits L1(S+Z6) for both learners, 22 stocks, five development folds and the audit, ten placebo seeds

Writes local_runs/redundancy_placebo/predictions/seedXX_<ASSET>.csv and fidelity/seedXX_<ASSET>.csv.
Rerunning the same command resumes.
"""
import redundancy_common as rc  # sets single-thread BLAS before numpy is imported
import redundancy_integrity as ri

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

TRIO = ["Daily_Return", "Momentum_5", "EMA8_13_State"]
SHIFTED = ["Volatility_20", "Drawdown", "Volume_Ratio"]


def ema_spread(asset, frame):
    """(EMA8 - EMA13) / EMA13 on the raw series, aligned to the model rows; its sign is EMA8_13_State."""
    source = pd.read_csv(rc.STUDY / "newdata/normalized" / f"{asset}.csv", parse_dates=["Date"])
    c = source.SourceClose
    e8, e13 = c.ewm(span=8, adjust=False).mean(), c.ewm(span=13, adjust=False).mean()
    spread = ((e8 - e13) / e13).to_numpy(float)[frame.RawRow.to_numpy(int)]
    if not np.array_equal((spread > 0).astype(int), frame.EMA8_13_State.to_numpy(int)):
        raise AssertionError(f"{asset}: EMA spread does not reproduce EMA8_13_State")
    if not np.array_equal(source.Date.to_numpy()[frame.RawRow.to_numpy(int)], frame.Date.to_numpy()):
        raise AssertionError(f"{asset}: raw rows and model dates do not align")
    return spread


def spline_basis(s, knots):
    return np.column_stack([np.ones_like(s), s, s ** 2, s ** 3] + [np.clip(s - k, 0, None) ** 3 for k in knots])


def placebo_frame(asset, seed, frame):
    s = frame.S.to_numpy(float)
    delta = ri.placebo_shift(asset, seed, len(s))
    work = np.column_stack([frame.Daily_Return.to_numpy(float), frame.Momentum_5.to_numpy(float),
                            ema_spread(asset, frame)])
    basis = spline_basis(s, np.quantile(s, [0.1, 0.3, 0.5, 0.7, 0.9]))
    coef, *_ = np.linalg.lstsq(basis, work, rcond=None)
    fitted = basis @ coef
    placebo = fitted + np.roll(work - fitted, -delta, axis=0)      # row t takes the residual of row t + delta
    out = frame.copy()
    out["Daily_Return"] = placebo[:, 0]
    out["Momentum_5"] = placebo[:, 1]
    out["EMA8_13_State"] = (placebo[:, 2] > 0).astype(int)
    for name in SHIFTED:
        out[name] = np.roll(frame[name].to_numpy(float), -delta)
    return out, delta


def fidelity(asset, seed, delta, real, fake):
    s = real.S.to_numpy(float)
    rows = []
    for kind, f in (("F6", real), ("Z6", fake)):
        x = f[rc.FEATURES].to_numpy(float)
        rec = {"asset": asset, "seed": seed, "delta": delta, "set": kind,
               "r2_S_on_first_three": r2(s, x[:, :3]), "r2_S_on_six": r2(s, x)}
        for j, name in enumerate(rc.FEATURES):
            rec[f"corr_with_S__{name}"] = float(np.corrcoef(x[:, j], s)[0, 1])
            rec[f"lag1_autocorr__{name}"] = float(np.corrcoef(x[:-1, j], x[1:, j])[0, 1])
        rows.append(rec)
    return rows


def r2(y, x):
    x1 = np.column_stack([np.ones(len(y)), x])
    b, *_ = np.linalg.lstsq(x1, y, rcond=None)
    return float(1 - np.var(y - x1 @ b) / np.var(y))


def run_job(job):
    seed, asset, out_root = job
    started = time.monotonic()
    real = rc.rx.load_frame(asset).copy()
    fake, delta = placebo_frame(asset, seed, real)
    splits = rc.rx.normalized_splits(real, rc.PLAN)
    rows = []
    for model in rc.MODELS:
        for split in splits:
            test, p, index = rc.tuned_predictions(rc.l1_task(asset, split, model, "M1"), fake, split)
            rows.append(pd.DataFrame({"Asset": asset, "Period": split["period"], "Fold": split["fold"],
                                      "Model": model, "Seed": seed, "Delta": delta,
                                      "Date": test.Date.dt.strftime("%Y-%m-%d").to_numpy(),
                                      "Actual": test.LabelL1.to_numpy(int), "Probability": p,
                                      "Prediction": (p >= rc.THRESHOLD).astype(int), "Selected": index}))
    rc.write_csv_atomic(pd.DataFrame(fidelity(asset, seed, delta, real, fake)),
                        Path(out_root) / "fidelity" / f"seed{seed:02d}_{asset}.csv")
    rc.write_csv_atomic(pd.concat(rows, ignore_index=True), Path(out_root) / "predictions" / f"seed{seed:02d}_{asset}.csv")
    return seed, asset, time.monotonic() - started


def check_reproduction(assets):
    """Refit the real L1 main tasks and compare with archives/main/saved_run/all_predictions.csv."""
    archived = pd.read_csv(rc.SAVED / "saved_run/all_predictions.csv")
    archived = archived[(archived.Label == "L1") & (archived.Representation == "main")]
    report = []
    for asset in assets:
        frame = rc.rx.load_frame(asset)
        for split in rc.rx.normalized_splits(frame, rc.PLAN):
            for model in rc.MODELS:
                for input_set in ("M0", "M1"):
                    test, p, _ = rc.tuned_predictions(rc.l1_task(asset, split, model, input_set), frame, split)
                    ref = archived[(archived.Asset == asset) & (archived.Period == split["period"]) &
                                   (archived.Fold == split["fold"]) & (archived.Model == model) &
                                   (archived.Input == input_set)].sort_values("Date")
                    dates = test.Date.dt.strftime("%Y-%m-%d").to_numpy()
                    if len(ref) != len(dates) or not (ref.Date.to_numpy() == dates).all():
                        raise AssertionError(f"archived rows do not align for {asset} {split['period']} {split['fold']}")
                    report.append({"asset": asset, "period": split["period"], "fold": split["fold"], "model": model,
                                   "input": input_set, "rows": len(dates),
                                   "prediction_mismatches": int(((p >= rc.THRESHOLD).astype(int) != ref.Prediction.to_numpy()).sum()),
                                   "max_abs_probability_diff": float(np.max(np.abs(p - ref.Probability.to_numpy())))})
    out = pd.DataFrame(report)
    summary = {"tasks": len(out), "prediction_mismatches": int(out.prediction_mismatches.sum()),
               "max_abs_probability_diff": float(out.max_abs_probability_diff.max())}
    summary["passed"] = summary["prediction_mismatches"] == 0 and summary["max_abs_probability_diff"] < 1e-6
    print(json.dumps(summary), flush=True)
    return summary, out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=ri.PLACEBO_SEEDS)
    parser.add_argument("--assets", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--check-reproduction", action="store_true")
    args = parser.parse_args()
    assets = args.assets or rc.ASSETS
    if len(assets) != len(set(assets)) or not set(assets) <= set(rc.ASSETS):
        parser.error("--assets must contain distinct members of the additional 22 stocks")
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    out_root = ri.output_root(args.output or rc.ROOT / "local_runs/redundancy_placebo")
    identity = rc.verify_environment()
    if args.check_reproduction:
        ri.verify_archived_outputs("saved_run/all_predictions.csv")
        summary_path = ri.output_root(out_root / "reproduction_check.json")
        detail_path = ri.output_root(out_root / "reproduction_check_tasks.csv")
        out_root.mkdir(parents=True, exist_ok=True)
        summary, detail = check_reproduction(assets)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        detail.to_csv(detail_path, index=False)
        sys.exit(0 if summary["passed"] else 1)
    settings = ri.placebo_settings(args.seeds, assets, identity)
    with ri.run_lock(out_root):
        ri.prepare_run(out_root, settings, args.workers)
        completed = ri.scan_placebo(out_root, settings)
        jobs = [(seed, asset, str(out_root)) for seed in range(args.seeds) for asset in assets
                if (seed, asset) not in completed]
        total = args.seeds * len(assets)
        print(json.dumps({"status": "starting", "jobs_total": total, "already_done": len(completed),
                          "pending": len(jobs), "workers": args.workers}), flush=True)
        if jobs:
            run_pending(jobs, args.workers)
            completed = ri.scan_placebo(out_root, settings, require_complete=True)
        print(json.dumps({"status": "finished", "files": len(completed), "expected": total}), flush=True)


def run_pending(jobs, workers):
    start, done = time.monotonic(), 0
    if workers == 1:
        results = (run_job(job) for job in jobs)
        for seed, asset, _ in results:
            done += 1
            print(json.dumps({"done": done, "pending": len(jobs), "latest": f"seed{seed:02d}_{asset}"}), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            futures = [ex.submit(run_job, job) for job in jobs]
            for future in as_completed(futures):
                seed, asset, _ = future.result()
                done += 1
                if done % 11 == 0 or done == len(jobs):
                    elapsed = time.monotonic() - start
                    print(json.dumps({"done": done, "pending": len(jobs), "elapsed_min": round(elapsed / 60, 1),
                                      "eta_min": round(elapsed / done * (len(jobs) - done) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
