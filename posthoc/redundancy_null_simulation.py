"""Null simulation for the redundancy hypothesis.

In each replicate, the sign of every daily log return of every stock is drawn at random with probability
1/2. Magnitudes and volumes are kept, prices are rebuilt from the first raw close, and the frozen
preparation code (prepare_inputs.prepare) recomputes S, the six features and L1 on the fixed calendar.
Return direction is then unpredictable, so the best rule at the 0.5 threshold is the sign of S, and the six
features carry no information about L1 beyond S. L1(S) and L1(S+F6) are fitted with the frozen engine for
both learners, the five development folds and the audit, for the additional 22 stocks. The spread of
BA(S+F6) - BA(S) over replicates is the loss expected from redundancy alone.

--variant constant replaces every magnitude by the stock's mean absolute log return, which removes
volatility clustering (optional mechanism check).

Run from the repository root:
    .venv/bin/python posthoc/redundancy_null_simulation.py --reps 200 --workers 8

Writes one CSV per replicate and stock to local_runs/redundancy_null_<variant>/reps/ with per-fold
confusion counts, ROC-AUC and the selected candidate. Rerunning the same command resumes.
"""
import redundancy_common as rc  # sets single-thread BLAS before numpy is imported
import redundancy_integrity as ri

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = {"clustered": 1, "constant": 2}


def simulated_frame(asset, rep, variant):
    source = pd.read_csv(rc.STUDY / "newdata/normalized" / f"{asset}.csv", parse_dates=["Date"])
    close = source.SourceClose.to_numpy(float)
    log_returns = np.diff(np.log(close))
    magnitude = np.abs(log_returns)
    if variant == "constant":
        magnitude = np.full_like(magnitude, magnitude.mean())
    rng = np.random.default_rng([rc.SEED_BASE, VARIANTS[variant], rep, rc.ASSETS.index(asset)])
    signs = rng.choice(np.array([-1.0, 1.0]), size=len(magnitude))
    synthetic = source.copy()
    synthetic["SourceClose"] = close[0] * np.exp(np.concatenate([[0.0], np.cumsum(signs * magnitude)]))
    frame = rc.pi.prepare(synthetic, rc.PLAN)
    if len(frame) != 2457 or frame.Phase.value_counts().to_dict() != {
            "development": 2045, "retrospective_audit": 406, "boundary_purge": 6}:
        raise AssertionError(f"{asset} rep {rep}: simulated origins differ from the fixed calendar")
    return frame


def run_job(job):
    rep, asset, variant, out_dir = job
    started = time.monotonic()
    frame = simulated_frame(asset, rep, variant)
    splits = rc.rx.normalized_splits(frame, rc.PLAN)
    rows = []
    for model in rc.MODELS:
        for input_set in ("M0", "M1"):
            dev_y, dev_p = [], []
            for split in splits:
                test, p, index = rc.tuned_predictions(rc.l1_task(asset, split, model, input_set), frame, split)
                y = test.LabelL1.to_numpy(int)
                rows.append(dict(rep=rep, asset=asset, model=model, input=input_set, period=split["period"],
                                 fold=str(split["fold"]), selected=index, **rc.fold_record(y, p)))
                if split["period"] == "development":
                    dev_y.append(y)
                    dev_p.append(p)
            rows.append(dict(rep=rep, asset=asset, model=model, input=input_set, period="development",
                             fold="pooled", selected=-1, **rc.fold_record(np.concatenate(dev_y), np.concatenate(dev_p))))
    out = pd.DataFrame(rows)
    out["variant"] = variant
    rc.write_csv_atomic(out, Path(out_dir) / f"rep{rep:03d}_{asset}.csv")
    return rep, asset, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=ri.NULL_REPS, help="number of replicates (default %(default)s)")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="clustered")
    parser.add_argument("--assets", nargs="+", default=None, help="subset of the 22 stocks (smoke test only)")
    parser.add_argument("--workers", type=int, default=max(1, (os_cpu() or 2) - 1))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    assets = args.assets or rc.ASSETS
    if len(assets) != len(set(assets)) or not set(assets) <= set(rc.ASSETS):
        parser.error("--assets must contain distinct members of the additional 22 stocks")
    if args.reps < 1:
        parser.error("--reps must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    out_root = ri.output_root(args.output or rc.ROOT / f"local_runs/redundancy_null_{args.variant}")
    identity = rc.verify_environment()
    settings = ri.null_settings(args.variant, args.reps, assets, identity)
    with ri.run_lock(out_root):
        ri.prepare_run(out_root, settings, args.workers)
        completed = ri.scan_null(out_root, settings)
        rep_dir = str(out_root / "reps")
        jobs = [(rep, asset, args.variant, rep_dir) for rep in range(args.reps) for asset in assets
                if (rep, asset) not in completed]
        total = args.reps * len(assets)
        print(json.dumps({"status": "starting", "variant": args.variant, "jobs_total": total,
                          "already_done": len(completed), "pending": len(jobs), "workers": args.workers}), flush=True)
        if jobs:
            run_pending(jobs, args.workers)
            completed = ri.scan_null(out_root, settings, require_complete=True)
        print(json.dumps({"status": "finished", "files": len(completed), "expected": total}), flush=True)


def run_pending(jobs, workers):
    start, done = time.monotonic(), 0
    if workers == 1:
        iterator = (run_job(job) for job in jobs)
        for rep, asset, _ in iterator:
            done += 1
            report(done, len(jobs), start, rep, asset)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            futures = [ex.submit(run_job, job) for job in jobs]
            for future in as_completed(futures):
                rep, asset, _ = future.result()
                done += 1
                report(done, len(jobs), start, rep, asset)


def report(done, pending, start, rep, asset):
    if done % 22 == 0 or done == pending:
        elapsed = time.monotonic() - start
        eta = elapsed / done * (pending - done)
        print(json.dumps({"done": done, "pending": pending, "latest": f"rep{rep:03d}_{asset}",
                          "elapsed_min": round(elapsed / 60, 1), "eta_min": round(eta / 60, 1)}), flush=True)


def os_cpu():
    import os
    return os.cpu_count()


if __name__ == "__main__":
    main()
