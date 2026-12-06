"""Threshold-free check of the feature increments with ROC-AUC.

Balanced accuracy depends on the 0.5 decision threshold. This script repeats every comparison of
the paper with the area under the ROC curve computed from the saved predicted probabilities, so no
model is refitted. For each stock it computes AUC(M1) - AUC(M0), averages the increments over the
additional 22 stocks, and reuses the archived paired circular-block draws (20-session blocks,
2,000 draws) and the three Holm families of the paper.

Development AUC is reported under two aggregation rules:
    fold-averaged  AUC within each of the five folds, averaged with equal weight (main AUC rule,
                   because pooled AUC ranks scores produced by different fold models together)
    pooled         AUC over each stock's 1,250 concatenated out-of-fold probabilities
The audit period is a single segment, so both rules coincide there.

It also writes the share of up-labels and up-predictions in each development fold, which
Section IV-G uses to describe how class balance differs between folds.

Run from the repository root:
    .venv/bin/python posthoc/roc_auc_increments.py

Writes posthoc/output/roc_auc_increments.csv, posthoc/output/roc_auc_levels.csv and
posthoc/output/fold_class_balance.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("LR", "XGBoost")
BLOCK = 20


def weighted_auc(y, score, weights):
    """ROC-AUC of one score column under each row of origin weights (ties count one half)."""
    order = np.argsort(score, kind="mergesort")
    s, yy = score[order], y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    w = weights[:, order]
    pos = np.add.reduceat(w * yy, starts, axis=1)
    neg = np.add.reduceat(w * (1 - yy), starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    den = pos.sum(1) * neg.sum(1)
    if np.any(den == 0):
        raise ValueError("a draw contains only one class")
    return (pos * (below + 0.5 * neg)).sum(1) / den


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root
    stats_dir = root / "archives/main/saved_statistics"
    out_dir = root / "posthoc/output"
    study = root / "archives/main/research/cross_industry"
    expansion = set(json.loads((study / "sample_manifest.json").read_text())["expansion_assets"])
    main_pred = pd.read_csv(root / "archives/main/saved_run/all_predictions.csv")
    supp_files = sorted((root / "archives/supplement/runs").glob("*/all_predictions.csv"))
    if len(supp_files) != 1:
        raise ValueError(f"expected one supplementary run, found {len(supp_files)}")
    supp_pred = pd.read_csv(supp_files[0])
    supp_rep = supp_pred.Representation.iloc[0]
    pred = pd.concat([main_pred, supp_pred], ignore_index=True)

    # comparison key -> (representation, model, label)
    keys = {"LR L1": ("main", "LR", "L1"), "LR L2": ("main", "LR", "L2"),
            "XGBoost L1": ("main", "XGBoost", "L1"), "XGBoost L2": ("main", "XGBoost", "L2"),
            "LR L1 SV": ("sensitivity", "LR", "L1"), "XGBoost L1 SV": ("sensitivity", "XGBoost", "L1"),
            "LR L2S": (supp_rep, "LR", "L2"), "XGBoost L2S": (supp_rep, "XGBoost", "L2")}
    effects = [("primary", "LR L1", lambda d: d["LR L1"]), ("primary", "LR L2", lambda d: d["LR L2"]),
               ("primary", "XGBoost L1", lambda d: d["XGBoost L1"]), ("primary", "XGBoost L2", lambda d: d["XGBoost L2"]),
               ("primary", "LR L1-L2 contrast", lambda d: d["LR L1"] - d["LR L2"]),
               ("primary", "XGBoost L1-L2 contrast", lambda d: d["XGBoost L1"] - d["XGBoost L2"]),
               ("secondary", "LR L1, volatility in reference", lambda d: d["LR L1 SV"]),
               ("secondary", "XGBoost L1, volatility in reference", lambda d: d["XGBoost L1 SV"]),
               ("supplementary", "LR L2(S)", lambda d: d["LR L2S"]), ("supplementary", "XGBoost L2(S)", lambda d: d["XGBoost L2S"]),
               ("supplementary", "LR Gamma", lambda d: d["LR L1"] - d["LR L2S"]),
               ("supplementary", "XGBoost Gamma", lambda d: d["XGBoost L1"] - d["XGBoost L2S"])]

    rows, levels, balance = [], [], []
    results = {}
    for period in ("development", "audit"):
        z = np.load(stats_dir / f"draw_indices_{period}_block{BLOCK}.npz", allow_pickle=False)
        idx, folds = z["indices"].astype(np.int64), z["folds"]
        assets, dates = [str(a) for a in z["assets"]], z["dates"].astype(str)
        n, n_draws = len(dates), len(idx)
        weights = np.zeros((n_draws, n))
        np.add.at(weights, (np.arange(n_draws)[:, None], idx), 1)
        ones = np.ones((1, n))
        fold_ids = np.unique(folds)
        groups = pred[pred.Period == period].groupby(["Asset", "Representation", "Model", "Label", "Input"])
        keep = [a for a in assets if a in expansion]
        rules = ["pooled", "fold-averaged"] if period == "development" else ["pooled"]
        inc = {rule: {k: ([], []) for k in keys} for rule in rules}   # point, draws per asset
        for asset in keep:
            for name, (rep, model, label) in keys.items():
                cols = {}
                for inp in ("M0", "M1"):
                    g = groups.get_group((asset, rep, model, label, inp)).sort_values("Date")
                    if not (g.Date.astype(str).values == dates).all():
                        raise ValueError(f"date mismatch {asset} {name} {inp}")
                    cols[inp] = (g.Actual.to_numpy(float), g.Probability.to_numpy(float))
                y = cols["M0"][0]
                for rule in rules:
                    vals = {}
                    for inp in ("M0", "M1"):
                        s = cols[inp][1]
                        if rule == "pooled":
                            pt, dr = weighted_auc(y, s, ones)[0], weighted_auc(y, s, weights)
                        else:
                            m = [folds == f for f in fold_ids]
                            pt = np.mean([weighted_auc(y[k], s[k], ones[:, k])[0] for k in m])
                            dr = np.mean([weighted_auc(y[k], s[k], weights[:, k]) for k in m], axis=0)
                        vals[inp] = (pt, dr)
                        levels.append(dict(period=period, aggregation=rule, asset=asset, comparison=name,
                                           input=inp, roc_auc=pt))
                    inc[rule][name][0].append(vals["M1"][0] - vals["M0"][0])
                    inc[rule][name][1].append(vals["M1"][1] - vals["M0"][1])
            if period == "development":
                for f in fold_ids:
                    k = folds == f
                    for label, rep, model in (("L1", "main", "LR"), ("L2", "main", "LR"), ("L2", "main", "XGBoost")):
                        g = groups.get_group((asset, rep, model, label, "M1")).sort_values("Date")
                        balance.append(dict(asset=asset, fold=int(f), label=label, model=model,
                                            up_label_share=g.Actual.to_numpy()[k].mean(),
                                            up_prediction_share=g.Prediction.to_numpy()[k].mean(), n=int(k.sum())))
        for rule in rules:
            pt = {k: np.mean(v[0]) for k, v in inc[rule].items()}
            dr = {k: np.mean(v[1], axis=0) for k, v in inc[rule].items()}
            results[(period, rule)] = (pt, dr)
        if period == "audit":
            results[(period, "fold-averaged")] = results[(period, "pooled")]

    for rule in ("pooled", "fold-averaged"):
        table = []
        for period in ("development", "audit"):
            pt, dr = results[(period, rule)]
            for family, name, fn in effects:
                d, draws = fn(pt), fn(dr)
                p = (1 + np.sum(np.abs(draws - d) >= abs(d))) / (len(draws) + 1)
                table.append(dict(period=period, aggregation=rule, family=family, effect=name,
                                  delta_auc_pp=100 * d, ci_low_pp=100 * np.quantile(draws, 0.025),
                                  ci_high_pp=100 * np.quantile(draws, 0.975), p=p))
        for family in ("primary", "secondary", "supplementary"):
            members = [r for r in table if r["family"] == family]
            for r, adjusted in zip(members, holm([r["p"] for r in members])):
                r["holm_p"] = adjusted
                r["family_size"] = len(members)
        rows += table

    out_dir.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "roc_auc_increments.csv", index=False)
    pd.DataFrame(levels).to_csv(out_dir / "roc_auc_levels.csv", index=False)
    pd.DataFrame(balance).to_csv(out_dir / "fold_class_balance.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
