"""Statistics for the post hoc redundancy analyses.

1. Null simulation. The observed increment BA(S+F6) - BA(S) of the paper (additional 22 stocks, archived
   predictions) is compared with its distribution over the simulated replicates, in which the features carry
   no information beyond S. Reported per learner and period: null mean, SD and 2.5/97.5% quantiles, a two-sided
   Monte Carlo p-value  p = (1 + #{|null - null mean| >= |observed - null mean|}) / (R + 1),  the excess loss
   observed - null mean with the interval [observed - q97.5, observed - q2.5], and the share of the observed
   loss reproduced by the null mean. Holm within each family of four tests (2 learners x development and audit)
   per aggregation rule and metric. Primary: pooled balanced accuracy, as in the paper.
2. Placebo features. Real S and labels, features replaced by Z6 (10 seeds). Effects, averaged over seeds:
       delta_Z = BA(S+Z6) - BA(S)        loss produced by redundant features without extra information
       C       = BA(S+F6) - BA(S+Z6)     what the real features' extra content does (negative = harmful)
   Paired circular-block bootstrap with the archived 20-session draws (2,000 per period), p-values as in the
   paper, Holm within each family of eight tests (2 effects x 2 learners x 2 periods) per aggregation rule.
   BA(S+F6) - BA(S) is recomputed from the archive as a check against Table VII.

Run from the repository root after the simulation and placebo runs:
    .venv/bin/python posthoc/redundancy_analysis.py

Requires complete formal runs. Use --check-only to validate inputs without writing tables.
Writes posthoc/output/redundancy_*.csv and posthoc/output/redundancy_summary.md.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import redundancy_integrity as ri

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "archives/main/research/cross_industry"
SAVED = ROOT / "archives/main"
ASSETS = json.loads((STUDY / "sample_manifest.json").read_text())["expansion_assets"]
MODELS = ("LR", "XGBoost")
BLOCK = 20
QUANTITIES = ["BA_dev_pooled", "BA_dev_fold_averaged", "BA_audit",
              "AUC_dev_pooled", "AUC_dev_fold_averaged", "AUC_audit"]
FAMILIES = {"BA pooled (primary)": ["BA_dev_pooled", "BA_audit"],
            "BA fold-averaged": ["BA_dev_fold_averaged", "BA_audit"],
            "AUC pooled": ["AUC_dev_pooled", "AUC_audit"],
            "AUC fold-averaged": ["AUC_dev_fold_averaged", "AUC_audit"]}


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def markdown(frame):
    """Plain Markdown table (no extra package needed)."""
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |")
    return "\n".join(lines)


def ba(tp, tn, n, n_pos):
    return 0.5 * (tp / n_pos + tn / (n - n_pos))


# ----------------------------------------------------------------------------------------------- observed
def observed_levels():
    pred = pd.read_csv(SAVED / "saved_run/all_predictions.csv")
    pred = pred[(pred.Label == "L1") & (pred.Representation == "main") & pred.Asset.isin(ASSETS)]
    rows = []
    for (asset, model, input_set), g in pred.groupby(["Asset", "Model", "Input"]):
        rec = {"asset": asset, "model": model, "input": input_set}
        dev, aud = g[g.Period == "development"], g[g.Period == "audit"]
        def stats(d):
            y, p, q = d.Actual.to_numpy(int), d.Prediction.to_numpy(int), d.Probability.to_numpy(float)
            return ba(((q >= 0.5) & (y == 1)).sum(), ((q < 0.5) & (y == 0)).sum(), len(y), y.sum()), roc_auc_score(y, q), p
        rec["BA_dev_pooled"], rec["AUC_dev_pooled"], _ = stats(dev)
        folds = [stats(dev[dev.Fold == f]) for f in range(1, 6)]
        rec["BA_dev_fold_averaged"] = np.mean([f[0] for f in folds])
        rec["AUC_dev_fold_averaged"] = np.mean([f[1] for f in folds])
        rec["BA_audit"], rec["AUC_audit"], _ = stats(aud)
        for f in range(1, 6):
            rec[f"BA_fold{f}"] = folds[f - 1][0]
        rec["BA_fold6"] = rec["BA_audit"]
        rows.append(rec)
    out = pd.DataFrame(rows)
    if len(out) != len(ASSETS) * 4:
        raise AssertionError("archived L1 predictions incomplete for the 22 stocks")
    return out


# ----------------------------------------------------------------------------------------------- null
def null_levels(files):
    d = pd.concat([pd.read_csv(f, dtype={"fold": str}) for f in sorted(files)], ignore_index=True)
    d["BA"] = ba(d.tp, d.tn, d.n, d.n_pos)
    rows = []
    for (rep, asset, model, input_set), g in d.groupby(["rep", "asset", "model", "input"]):
        g = g.set_index("fold")
        dev = g.loc[[str(f) for f in range(1, 6)]]
        rec = {"rep": rep, "asset": asset, "model": model, "input": input_set,
               "BA_dev_pooled": g.loc["pooled", "BA"], "BA_dev_fold_averaged": dev.BA.mean(),
               "BA_audit": g.loc["6", "BA"], "AUC_dev_pooled": g.loc["pooled", "auc"],
               "AUC_dev_fold_averaged": dev.auc.mean(), "AUC_audit": g.loc["6", "auc"]}
        for f in range(1, 7):
            rec[f"BA_fold{f}"] = g.loc[str(f), "BA"]
        rows.append(rec)
    levels = pd.DataFrame(rows)
    tuning = d[d.fold != "pooled"].groupby(["model", "input"]).selected.value_counts(normalize=True)
    return levels, tuning.rename("share").reset_index()


def increments(levels, cols, by):
    m1 = levels[levels.input == "M1"].set_index(by + ["asset"])[cols]
    m0 = levels[levels.input == "M0"].set_index(by + ["asset"])[cols]
    return (m1 - m0).groupby(level=by).mean()


def null_tables(variant, files, obs):
    levels, tuning = null_levels(files)
    reps = levels.rep.nunique()
    fold_cols = [f"BA_fold{f}" for f in range(1, 7)]
    null_inc = increments(levels, QUANTITIES + fold_cols, ["rep", "model"])          # (rep, model) x quantity
    obs_inc = increments(obs.assign(rep=0), QUANTITIES + fold_cols, ["model"])
    null_m0 = levels[levels.input == "M0"].groupby("model")[QUANTITIES].mean()
    obs_m0 = obs[obs.input == "M0"].groupby("model")[QUANTITIES].mean()
    summary = []
    for model in MODELS:
        nd = null_inc.xs(model, level="model")
        for q in QUANTITIES:
            x, o = nd[q].to_numpy(), float(obs_inc.loc[model, q])
            mean = x.mean()
            lo, hi = np.quantile(x, [0.025, 0.975])
            p = (1 + np.sum(np.abs(x - mean) >= abs(o - mean))) / (len(x) + 1)
            summary.append({"variant": variant, "model": model, "quantity": q, "reps": reps,
                            "observed_pp": 100 * o, "null_mean_pp": 100 * mean, "null_sd_pp": 100 * x.std(ddof=1),
                            "null_q025_pp": 100 * lo, "null_q975_pp": 100 * hi, "mc_p": p,
                            "excess_pp": 100 * (o - mean), "excess_low_pp": 100 * (o - hi), "excess_high_pp": 100 * (o - lo),
                            "share_reproduced": mean / o if o != 0 else np.nan,
                            "null_M0_level": float(null_m0.loc[model, q]), "observed_M0_level": float(obs_m0.loc[model, q])})
    summary = pd.DataFrame(summary)
    for family, qs in FAMILIES.items():
        mask = summary.quantity.isin(qs)
        summary.loc[mask, f"holm_p__{family}"] = holm(summary.loc[mask, "mc_p"])
    by_fold = []
    for model in MODELS:
        nd = null_inc.xs(model, level="model")
        for f in range(1, 7):
            c = f"BA_fold{f}"
            by_fold.append({"variant": variant, "model": model, "fold": f if f < 6 else "audit",
                            "observed_pp": 100 * float(obs_inc.loc[model, c]), "null_mean_pp": 100 * nd[c].mean(),
                            "null_sd_pp": 100 * nd[c].std(ddof=1)})
    tuning.insert(0, "variant", variant)
    return summary, pd.DataFrame(by_fold), tuning


# ----------------------------------------------------------------------------------------------- placebo
def ba_increment(y, p0, p1, w):
    """BA(p1) - BA(p0) per column under origin weights w: y, p0, p1 (n, k) 0/1; w (draws, n)."""
    pos = w @ y
    neg = w.sum(1)[:, None] - pos
    if np.any(pos == 0) or np.any(neg == 0):
        raise ValueError("a draw contains only one class")
    d = p1 - p0
    return 0.5 * ((w @ (d * y)) / pos + (w @ (-d * (1 - y))) / neg)


def placebo_tables(files):
    prediction_files = sorted(prediction for prediction, _ in files)
    pz = pd.concat([pd.read_csv(f) for f in prediction_files], ignore_index=True)
    seeds = sorted(pz.Seed.unique())
    expected = {(s, a) for s in seeds for a in ASSETS}
    if set(map(tuple, pz[["Seed", "Asset"]].drop_duplicates().to_numpy())) != expected:
        raise AssertionError("placebo predictions incomplete: rerun redundancy_placebo.py")
    arch = pd.read_csv(SAVED / "saved_run/all_predictions.csv")
    arch = arch[(arch.Label == "L1") & (arch.Representation == "main") & arch.Asset.isin(ASSETS)]
    rows, seed_rows = [], []
    for period in ("development", "audit"):
        z = np.load(SAVED / f"saved_statistics/draw_indices_{period}_block{BLOCK}.npz", allow_pickle=False)
        idx, folds = z["indices"].astype(np.int64), z["folds"]
        dates = z["dates"].astype(str)
        n = len(dates)
        w = np.zeros((len(idx), n))
        np.add.at(w, (np.arange(len(idx))[:, None], idx), 1)
        ones = np.ones((1, n))
        rules = ["pooled", "fold-averaged"] if period == "development" else ["single segment"]
        for model in MODELS:
            def column(frame):
                g = frame.sort_values("Date")
                if not (g.Date.astype(str).to_numpy() == dates).all():
                    raise AssertionError(f"date mismatch {model} {period}")
                return g
            y, m0, f6, zs = [], [], [], {s: [] for s in seeds}
            for asset in ASSETS:
                a = arch[(arch.Asset == asset) & (arch.Model == model) & (arch.Period == period)]
                g0, g1 = column(a[a.Input == "M0"]), column(a[a.Input == "M1"])
                y.append(g0.Actual.to_numpy())
                m0.append(g0.Prediction.to_numpy())
                f6.append(g1.Prediction.to_numpy())
                for s in seeds:
                    gz = column(pz[(pz.Seed == s) & (pz.Asset == asset) & (pz.Model == model) & (pz.Period == period)])
                    if not (gz.Actual.to_numpy() == g0.Actual.to_numpy()).all():
                        raise AssertionError("placebo labels differ from archived labels")
                    zs[s].append(gz.Prediction.to_numpy())
            y, m0, f6 = (np.stack(v, 1).astype(float) for v in (y, m0, f6))
            zs = {s: np.stack(v, 1).astype(float) for s, v in zs.items()}

            def effect(p0, p1, weights, rule):
                if rule == "fold-averaged":
                    return np.mean([ba_increment(y, p0, p1, weights * (folds == f)[None, :]) for f in np.unique(folds)], axis=0)
                return ba_increment(y, p0, p1, weights)

            for rule in rules:
                defs = {"delta_F6 (archive check)": [(m0, f6)],
                        "delta_Z": [(m0, zs[s]) for s in seeds],
                        "C = BA(S+F6) - BA(S+Z6)": [(zs[s], f6) for s in seeds]}
                for name, pairs in defs.items():
                    point_by_seed = [effect(p0, p1, ones, rule).mean() for p0, p1 in pairs]
                    draws = np.mean([effect(p0, p1, w, rule).mean(1) for p0, p1 in pairs], axis=0)
                    d = float(np.mean(point_by_seed))
                    p = (1 + np.sum(np.abs(draws - d) >= abs(d))) / (len(draws) + 1)
                    rows.append({"period": period, "rule": rule, "model": model, "effect": name, "seeds": len(pairs),
                                 "estimate_pp": 100 * d, "ci_low_pp": 100 * np.quantile(draws, 0.025),
                                 "ci_high_pp": 100 * np.quantile(draws, 0.975), "p": p})
                    if len(pairs) > 1:
                        seed_rows.append({"period": period, "rule": rule, "model": model, "effect": name,
                                          "seed_min_pp": 100 * min(point_by_seed), "seed_max_pp": 100 * max(point_by_seed),
                                          "seed_sd_pp": 100 * float(np.std(point_by_seed, ddof=1))})
    tests = pd.DataFrame(rows)
    for rule in ("pooled", "fold-averaged"):
        mask = tests.effect.ne("delta_F6 (archive check)") & tests.rule.isin([rule, "single segment"])
        tests.loc[mask, f"holm_p__{rule}"] = holm(tests.loc[mask, "p"])
    fid_files = sorted(fidelity for _, fidelity in files)
    fid = pd.concat([pd.read_csv(f) for f in fid_files], ignore_index=True)
    fidelity = fid.drop(columns=["asset", "seed", "delta"]).groupby("set").median().T
    fidelity.index.name = "statistic (median over stocks and seeds)"
    return tests, pd.DataFrame(seed_rows), fidelity.reset_index()


def write_results(out, null_files, placebo_files):
    obs = observed_levels()
    null_results = [null_tables(variant, files, obs) for variant, files in null_files.items()]
    summaries, folds, tunings = (pd.concat(frames, ignore_index=True) for frames in zip(*null_results))
    tests, seeds, fidelity = placebo_tables(placebo_files)

    md = ["# Redundancy analyses: results", ""]
    key = summaries[summaries.quantity.isin(["BA_dev_pooled", "BA_dev_fold_averaged", "BA_audit"])]
    md += ["## Null simulation (BA, percentage points)", "",
           markdown(key[["variant", "model", "quantity", "reps", "observed_pp", "null_mean_pp", "null_q025_pp", "null_q975_pp",
                "mc_p", "holm_p__BA pooled (primary)", "excess_pp", "excess_low_pp", "excess_high_pp",
                "share_reproduced", "null_M0_level", "observed_M0_level"]].round(4)), "",
           "## Null simulation by fold (BA increment, pp)", "", markdown(folds.round(3)), "",
           "## Placebo features (BA, percentage points)", "", markdown(tests.round(4)), "",
           "## Placebo fidelity", "", markdown(fidelity.round(3)), ""]
    summary = "\n".join(md)
    tables = {"redundancy_null_summary.csv": summaries, "redundancy_null_by_fold.csv": folds,
              "redundancy_null_tuning.csv": tunings, "redundancy_placebo_tests.csv": tests,
              "redundancy_placebo_seed_spread.csv": seeds, "redundancy_placebo_fidelity.csv": fidelity}
    filenames = [*tables, "redundancy_summary.md"]
    out.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        if (out / name).is_dir():
            raise IsADirectoryError(out / name)
    with TemporaryDirectory(prefix=".redundancy-", dir=out) as temporary:
        staging = Path(temporary)
        for name, frame in tables.items():
            frame.to_csv(staging / name, index=False)
        (staging / "redundancy_summary.md").write_text(summary + "\n", encoding="utf-8")
        for name in filenames:
            (staging / name).replace(out / name)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--null-dir", type=Path, default=ROOT / "local_runs/redundancy_null_clustered")
    parser.add_argument("--constant-dir", type=Path, default=ROOT / "local_runs/redundancy_null_constant")
    parser.add_argument("--placebo-dir", type=Path, default=ROOT / "local_runs/redundancy_placebo")
    parser.add_argument("--output", type=Path, default=ROOT / "posthoc/output")
    parser.add_argument("--check-only", action="store_true", help="Validate all formal inputs without writing tables")
    args = parser.parse_args()
    clustered, constant, placebo, out = (p.resolve() for p in (args.null_dir, args.constant_dir, args.placebo_dir, args.output))
    excluded = ((ROOT / "archives").resolve(), clustered, constant, placebo)
    if any(out.is_relative_to(directory) for directory in excluded):
        parser.error("--output must be outside archives and all input run directories")

    null_runs = [("clustered", clustered, ri.NULL_REPS)]
    if constant.exists():
        null_runs.append(("constant", constant, ri.CONSTANT_REPS))
    roots = sorted({root for _, root, _ in null_runs} | {placebo})
    for root in roots:
        if not root.is_dir():
            parser.error(f"Missing input run directory: {root}")

    with ExitStack() as locks:
        for root in roots:
            locks.enter_context(ri.run_lock(root))
        identity = ri.rc.verify_environment()
        if identity.get("unpinned_test"):
            raise ValueError("Formal redundancy summaries require the fixed study dependencies")
        ri.verify_archived_outputs("saved_run/all_predictions.csv",
                                   f"saved_statistics/draw_indices_development_block{BLOCK}.npz",
                                   f"saved_statistics/draw_indices_audit_block{BLOCK}.npz")
        null_files = {}
        for variant, root, reps in null_runs:
            settings = ri.null_settings(variant, reps, ASSETS, identity)
            ri.verify_manifest(root, settings)
            files = ri.scan_null(root, settings, require_complete=True)
            if len(files) != reps * len(ASSETS):
                raise ValueError(f"{root}: expected {reps * len(ASSETS)} null files, got {len(files)}")
            null_files[variant] = list(files.values())

        settings = ri.placebo_settings(ri.PLACEBO_SEEDS, ASSETS, identity)
        ri.verify_manifest(placebo, settings)
        pairs = ri.scan_placebo(placebo, settings, require_complete=True)
        expected_pairs = ri.PLACEBO_SEEDS * len(ASSETS)
        if len(pairs) != expected_pairs:
            raise ValueError(f"{placebo}: expected {expected_pairs} placebo file pairs, got {len(pairs)}")
        if args.check_only:
            print(json.dumps({"status": "verified", "clustered_replicate_files": len(null_files["clustered"]),
                              "constant_replicate_files": len(null_files.get("constant", [])),
                              "placebo_prediction_files": len(pairs), "placebo_fidelity_files": len(pairs)}))
            return
        write_results(out, null_files, list(pairs.values()))


if __name__ == "__main__":
    main()
