"""Fold-averaged sensitivity analysis of the balanced-accuracy increments.

The paper's primary rule pools each stock's 1,250 development predictions before computing
balanced accuracy (pooled BA). This script recomputes every development increment with the
alternative rule: balanced accuracy is computed inside each of the five folds and the five
values are averaged with equal weight (fold-averaged BA). The audit period is a single
segment, so its increments are identical under both rules.

The archived paired circular-block draws (block lengths 10, 20, 40) are reused unchanged,
so pooled and fold-averaged results are computed on exactly the same resamples. Holm
correction is applied within each of the three prespecified families:
    primary        12 tests (4 increments + 2 cross-label contrasts, x 2 periods)
    secondary       4 tests (volatility-augmented L1 reference, x 2 learners x 2 periods)
    supplementary   8 tests (matched-input L2(S) increments and Gamma, x 2 periods)

Run from the repository root:
    .venv/bin/python posthoc/fold_average_sensitivity.py

Writes posthoc/output/fold_average_sensitivity.csv (all rows) and prints the block-20 summary.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("LR", "XGBoost")
# (representation, model, label) for the main archive, in a fixed column order
MAIN_COLUMNS = [("main", "LR", "L1"), ("main", "LR", "L2"), ("main", "XGBoost", "L1"),
                ("main", "XGBoost", "L2"), ("sensitivity", "LR", "L1"), ("sensitivity", "XGBoost", "L1")]


def ba_increment(y, p0, p1, w):
    """Balanced-accuracy increment BA(M1) - BA(M0) for every column of y, under weights w.

    y, p0, p1: (n_origins, n_columns) arrays of 0/1. w: (n_draws, n_origins) origin weights.
    Returns (n_draws, n_columns).
    """
    pos = w @ y
    neg = w.sum(1)[:, None] - pos
    if np.any(pos == 0) or np.any(neg == 0):
        raise ValueError("a draw contains only one class")
    d = p1 - p0
    return 0.5 * ((w @ (d * y)) / pos + (w @ (-d * (1 - y))) / neg)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def load_columns(pred, period, assets, dates, keys):
    """Stack (Actual, M0, M1) series for each asset and key, aligned to the archived dates."""
    groups = pred[pred.Period == period].groupby(["Asset", "Representation", "Model", "Label", "Input"])
    ys, p0, p1 = [], [], []
    for asset in assets:
        for key in keys:
            m0 = groups.get_group((asset, *key, "M0")).sort_values("Date")
            m1 = groups.get_group((asset, *key, "M1")).sort_values("Date")
            if not (m0.Date.astype(str).values == dates).all() or not (m1.Date.astype(str).values == dates).all():
                raise ValueError(f"date mismatch for {asset} {key} {period}")
            ys.append(m0.Actual.values)
            p0.append(m0.Prediction.values)
            p1.append(m1.Prediction.values)
    return tuple(np.stack(v, 1).astype(float) for v in (ys, p0, p1))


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

    keys = MAIN_COLUMNS + [("main", m, "L1") for m in MODELS]          # last two repeat L1 for Gamma
    supp_keys = [(supp_pred.Representation.iloc[0], m, "L2") for m in MODELS]
    n_main, n_cols = len(MAIN_COLUMNS), len(keys) + len(supp_keys)

    def effects(x):
        """Map per-column increments (..., n_cols) to the 14 reported effects."""
        lr_l1, lr_l2, xg_l1, xg_l2, s_lr, s_xg = (x[..., i] for i in range(n_main))
        l2s_lr, l2s_xg = x[..., n_cols - 2], x[..., n_cols - 1]
        return {
            ("primary", "LR L1"): lr_l1, ("primary", "LR L2"): lr_l2,
            ("primary", "XGBoost L1"): xg_l1, ("primary", "XGBoost L2"): xg_l2,
            ("primary", "LR L1-L2 contrast"): lr_l1 - lr_l2,
            ("primary", "XGBoost L1-L2 contrast"): xg_l1 - xg_l2,
            ("secondary", "LR L1, volatility in reference"): s_lr,
            ("secondary", "XGBoost L1, volatility in reference"): s_xg,
            ("supplementary", "LR L2(S)"): l2s_lr, ("supplementary", "XGBoost L2(S)"): l2s_xg,
            ("supplementary", "LR Gamma"): lr_l1 - l2s_lr,
            ("supplementary", "XGBoost Gamma"): xg_l1 - l2s_xg,
        }

    rows = []
    for block in (10, 20, 40):
        results = {}
        for period in ("development", "audit"):
            z = np.load(stats_dir / f"draw_indices_{period}_block{block}.npz", allow_pickle=False)
            idx, folds = z["indices"].astype(np.int64), z["folds"]
            assets, dates = [str(a) for a in z["assets"]], z["dates"].astype(str)
            y_m, p0_m, p1_m = load_columns(main_pred, period, assets, dates, keys)
            y_s, p0_s, p1_s = load_columns(supp_pred, period, assets, dates, supp_keys)
            k_main, k_supp = len(keys), len(supp_keys)
            # interleave per asset: [main keys..., supp keys...] for each asset
            y = np.concatenate([np.concatenate([y_m[:, a * k_main:(a + 1) * k_main], y_s[:, a * k_supp:(a + 1) * k_supp]], 1)
                                for a in range(len(assets))], 1)
            p0 = np.concatenate([np.concatenate([p0_m[:, a * k_main:(a + 1) * k_main], p0_s[:, a * k_supp:(a + 1) * k_supp]], 1)
                                 for a in range(len(assets))], 1)
            p1 = np.concatenate([np.concatenate([p1_m[:, a * k_main:(a + 1) * k_main], p1_s[:, a * k_supp:(a + 1) * k_supp]], 1)
                                 for a in range(len(assets))], 1)
            n, n_draws = len(dates), len(idx)
            weights = np.zeros((n_draws, n))
            np.add.at(weights, (np.arange(n_draws)[:, None], idx), 1)
            keep = [i for i, a in enumerate(assets) if a in expansion]

            def group_mean(fn):
                point = fn(np.ones((1, n))).reshape(1, len(assets), n_cols)[0, keep].mean(0)
                draws = fn(weights).reshape(n_draws, len(assets), n_cols)[:, keep].mean(1)
                return effects(point), effects(draws)

            pooled = group_mean(lambda w: ba_increment(y, p0, p1, w))
            results[(period, "pooled")] = pooled
            if period == "development":
                fold_ids = np.unique(folds)
                results[(period, "fold-averaged")] = group_mean(
                    lambda w: np.mean([ba_increment(y, p0, p1, w * (folds == f)[None, :]) for f in fold_ids], axis=0))
                for f in fold_ids:
                    point = ba_increment(y, p0, p1, (folds == f)[None, :].astype(float))
                    point = effects(point.reshape(len(assets), n_cols)[keep].mean(0))
                    for (family, effect), value in point.items():
                        rows.append(dict(block=block, period=period, aggregation=f"fold {f}", family=family,
                                         effect=effect, estimate_pp=100 * value))
            else:
                results[(period, "fold-averaged")] = pooled

        for aggregation in ("pooled", "fold-averaged"):
            table = []
            for period in ("development", "audit"):
                point, draws = results[(period, aggregation)]
                for (family, effect), d in point.items():
                    dr = draws[(family, effect)]
                    p = (1 + np.sum(np.abs(dr - d) >= abs(d))) / (len(dr) + 1)
                    table.append(dict(block=block, period=period, aggregation=aggregation, family=family, effect=effect,
                                      estimate_pp=100 * d, ci_low_pp=100 * np.quantile(dr, 0.025),
                                      ci_high_pp=100 * np.quantile(dr, 0.975), p=p))
            for family in ("primary", "secondary", "supplementary"):
                members = [r for r in table if r["family"] == family]
                for r, adjusted in zip(members, holm([r["p"] for r in members])):
                    r["holm_p"] = adjusted
                    r["family_size"] = len(members)
            rows += table

    out = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "fold_average_sensitivity.csv", index=False)
    show = out[(out.block == 20) & (out.period == "development") & out.aggregation.isin(["pooled", "fold-averaged"])]
    pd.set_option("display.width", 220)
    print(show.drop(columns=["block", "period"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
