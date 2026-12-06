"""Post hoc analyses reported in the paper (outside the frozen experiment).

Run from the repository root:
    .venv/bin/python posthoc/run_all.py

Writes to posthoc/output/:
    sma_rule_by_window.csv  SMA-k rule vs. its random-walk value, k = 5, 10, 20 (Table VI)
    redundancy_with_S.csv   correlation of each feature with S, and R^2 of S (Table VIII)
    l2_aggregation.csv      pooled vs. fold-averaged L2 increments (Table XV)
    label_ties.csv          origins where decimal and frozen labels disagree (Section III-A)
    label_tie_effect.csv    main-archive tests redone with matched labels set to class 0
"""
import json
import math
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "archives/main/research/cross_industry"
SAVED = ROOT / "archives/main"
OUT = ROOT / "posthoc/output"

SAMPLE = json.loads((STUDY / "sample_manifest.json").read_text())
DESIGN = json.loads((STUDY / "protocol.json").read_text())["calendar_design"]
ASSETS, NEW = SAMPLE["all_assets"], SAMPLE["expansion_assets"]
FEATURES = ["Daily_Return", "Momentum_5", "EMA8_13_State", "Volatility_20", "Drawdown", "Volume_Ratio"]
COMPARISONS = [("main", "LR", "L1"), ("main", "LR", "L2"), ("main", "XGBoost", "L1"),
               ("main", "XGBoost", "L2"), ("sensitivity", "LR", "L1"), ("sensitivity", "XGBoost", "L1")]


def prices(asset, **kwargs):
    return pd.read_csv(STUDY / f"newdata/normalized/{asset}.csv", **kwargs)


def model_inputs(asset):
    return pd.read_csv(STUDY / f"newdata/model_inputs/{asset}.csv")


def balanced_accuracy(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())


def roc_auc(y, score):
    y = np.asarray(y)
    ranks = pd.Series(score).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def sma_rule_by_window():
    """Close > k-session SMA as a predictor of the k-session L1 label (all 25 stocks)."""
    rows = []
    for k in (5, 10, 20):
        rho2 = (k - 1) * (2 * k - 1) / ((k - 1) * (2 * k - 1) + (k + 1) * (2 * k + 1))
        dev, audit = [], []
        for asset in ASSETS:
            p = prices(asset, parse_dates=["Date"])
            past = p.SourceClose.rolling(k).mean()
            future = sum(p.SourceClose.shift(-j) for j in range(1, k + 1)) / k
            label = (future > past).astype(int)
            rule = (p.SourceClose > past).astype(int)
            in_dev = np.zeros(len(p), dtype=bool)
            for fold in DESIGN["outer_folds"]:
                in_dev |= p.Date.between(fold["test_start"], fold["test_end"]).to_numpy()
            in_audit = (p.Date.between(*DESIGN["retrospective_audit_origins"]) & future.notna()).to_numpy()
            dev.append(balanced_accuracy(label[in_dev], rule[in_dev]))
            audit.append(balanced_accuracy(label[in_audit], rule[in_audit]))
        rows.append({"window": k,
                     "random_walk_pct": 100 * (0.5 + math.asin(math.sqrt(rho2)) / math.pi),
                     "development_pct": 100 * np.mean(dev),
                     "audit_pct": 100 * np.mean(audit),
                     "audit_origins": int(in_audit.sum())})
    return pd.DataFrame(rows)


def redundancy_with_s():
    """Within-stock correlation of each feature with S, and R^2 of S on the features (additional 22)."""
    values = {name: [] for name in FEATURES + ["R2 first three", "R2 all six"]}
    for asset in NEW:
        m = model_inputs(asset).query("Phase != 'boundary_purge'")
        for name in FEATURES:
            values[name].append(np.corrcoef(m.S, m[name])[0, 1])
        for key, cols in (("R2 first three", FEATURES[:3]), ("R2 all six", FEATURES)):
            x = np.column_stack([np.ones(len(m)), m[cols]])
            residual = m.S - x @ np.linalg.lstsq(x, m.S, rcond=None)[0]
            values[key].append(1 - residual.var() / m.S.var())
    return pd.DataFrame([{"quantity": k, "median": np.median(v), "min": min(v), "max": max(v)}
                         for k, v in values.items()])


def l2_aggregation(pred):
    """Split the pooled L2 development increment into within- and between-fold parts (Appendix B)."""
    rows = []
    dev = pred.query("Period == 'development' and Representation == 'main' "
                     "and Label == 'L2' and Input == 'M1'")
    for (model, asset), g in dev[dev.Asset.isin(NEW)].groupby(["Model", "Asset"]):
        g = g.sort_values("Date")
        y, yhat, score, fold = (g[c].to_numpy() for c in ("Actual", "Prediction", "Probability", "Fold"))
        w, pi, q, j, ba, auc = ([] for _ in range(6))
        for k in np.unique(fold):
            s = fold == k
            w.append(s.mean())
            pi.append(y[s].mean())
            q.append(yhat[s].mean())
            j.append(yhat[s][y[s] == 1].mean() - yhat[s][y[s] == 0].mean())
            ba.append(balanced_accuracy(y[s], yhat[s]))
            auc.append(roc_auc(y[s], score[s]))
        w, pi, q, j = map(np.array, (w, pi, q, j))
        pi_bar, q_bar = w @ pi, w @ q
        scale = 2 * pi_bar * (1 - pi_bar)
        rows.append({"model": model,
                     "mean_fold_increment_pp": 100 * (np.mean(ba) - 0.5),
                     "within_fold_pp": 100 * (w * pi * (1 - pi) * j).sum() / scale,
                     "between_fold_pp": 100 * (w * (pi - pi_bar) * (q - q_bar)).sum() / scale,
                     "pooled_increment_pp": 100 * (balanced_accuracy(y, yhat) - 0.5),
                     "mean_fold_roc_auc": np.mean(auc),
                     "pooled_roc_auc": roc_auc(y, score)})
    return pd.DataFrame(rows).groupby("model").mean().reset_index()


def label_ties(pred):
    """Find origins where decimal arithmetic gives a different label from the frozen one.

    'stored': exact decimal arithmetic on the prices as stored in the CSV files.
    'quoted': prices restored to their shortest float32 decimal, i.e. the quoted value.
    """
    rows = []
    for asset in ASSETS:
        text = prices(asset, dtype=str).SourceClose
        versions = {"stored": [Decimal(v) for v in text],
                    "quoted": [Decimal(np.format_float_positional(np.float32(float(v)), unique=True, trim="-"))
                               for v in text]}
        for row in model_inputs(asset).itertuples(index=False):
            i = row.RawRow
            for name, close in versions.items():
                past, future = sum(close[i - 4:i + 1]), sum(close[i + 1:i + 6])
                for label, frozen, exact in (("L1", row.LabelL1, future > past),
                                             ("L2", row.LabelL2, future > 5 * close[i])):
                    if int(exact) != frozen:
                        rows.append({"asset": asset, "date": row.Date, "label": label, "definition": name})
    ties = (pd.DataFrame(rows).groupby(["asset", "date", "label"])["definition"]
            .agg("+".join).reset_index())
    evaluated = set(zip(pred.Asset, pred.Date, pred.Label))
    ties["evaluation_date"] = [k in evaluated for k in zip(ties.asset, ties.date, ties.label)]
    return ties


def increments(y, p0, p1, weights):
    """Paired BA increment for every column, under every row of date weights."""
    pos = weights @ y
    neg = weights.sum(axis=1, keepdims=True) - pos
    diff = p1 - p0
    return 0.5 * ((weights @ (diff * y)) / pos - (weights @ (diff * (1 - y))) / neg)


def tests(pred, block):
    """Estimates (pp) and Holm-adjusted p-values of the 16 tests, using the saved bootstrap draws."""
    est, draws = {}, {}
    new = [ASSETS.index(a) for a in NEW]
    for period in ("development", "audit"):
        cells = pred[pred.Period == period].sort_values("Date").groupby(
            ["Asset", "Representation", "Model", "Label", "Input"])
        y, p0, p1 = [], [], []
        for asset in ASSETS:
            for comparison in COMPARISONS:
                m0, m1 = cells.get_group((asset, *comparison, "M0")), cells.get_group((asset, *comparison, "M1"))
                y.append(m0.Actual.to_numpy())
                p0.append(m0.Prediction.to_numpy())
                p1.append(m1.Prediction.to_numpy())
        y, p0, p1 = (np.column_stack(v).astype(float) for v in (y, p0, p1))
        idx = np.load(SAVED / f"saved_statistics/draw_indices_{period}_block{block}.npz")["indices"]
        weights = np.zeros((len(idx), len(y)))
        np.add.at(weights, (np.arange(len(idx))[:, None], idx), 1)
        point = increments(y, p0, p1, np.ones((1, len(y)))).reshape(len(ASSETS), -1)[new].mean(axis=0)
        boot = increments(y, p0, p1, weights).reshape(len(idx), len(ASSETS), -1)[:, new].mean(axis=1)
        for i, comparison in enumerate(COMPARISONS):
            est[(period, " ".join(comparison))], draws[(period, " ".join(comparison))] = point[i], boot[:, i]
        for model, a, b in (("LR", 0, 1), ("XGBoost", 2, 3)):
            key = (period, f"L1-L2 contrast {model}")
            est[key], draws[key] = point[a] - point[b], boot[:, a] - boot[:, b]
    p = {k: (1 + np.sum(np.abs(draws[k] - est[k]) >= abs(est[k]))) / (len(draws[k]) + 1) for k in est}
    holm = {}
    for secondary in (False, True):
        keys = [k for k in est if ("sensitivity" in k[1]) == secondary]
        values = np.array([p[k] for k in keys])
        order = np.argsort(values, kind="stable")
        adjusted = np.empty(len(keys))
        adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(keys), 0, -1)))
        holm.update(zip(keys, adjusted))
    return {k: (100 * est[k], holm[k]) for k in est}


def tie_effect(pred, ties):
    tied = set(zip(ties.asset, ties.date, ties.label))
    hit = np.array([k in tied for k in zip(pred.Asset, pred.Date, pred.Label)])
    changed_rows = int((pred.loc[hit, "Actual"] != 0).sum())
    relabelled = pred.copy()
    relabelled.loc[hit, "Actual"] = 0
    rows = []
    for block in (10, 20, 40):
        before, after = tests(pred, block), tests(relabelled, block)
        rows += [{"block": block, "period": k[0], "test": k[1],
                  "estimate_pp": before[k][0], "estimate_relabelled_pp": after[k][0],
                  "holm_p": before[k][1], "holm_p_relabelled": after[k][1]} for k in before]
    return pd.DataFrame(rows), int(hit.sum()), changed_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(SAVED / "saved_run/all_predictions.csv")
    sma_rule_by_window().to_csv(OUT / "sma_rule_by_window.csv", index=False)
    redundancy_with_s().to_csv(OUT / "redundancy_with_S.csv", index=False)
    l2_aggregation(pred).to_csv(OUT / "l2_aggregation.csv", index=False)
    ties = label_ties(pred)
    ties.to_csv(OUT / "label_ties.csv", index=False)
    effect, matched_rows, changed_rows = tie_effect(pred, ties)
    effect.to_csv(OUT / "label_tie_effect.csv", index=False)

    flips = ((effect.holm_p < 0.05) != (effect.holm_p_relabelled < 0.05)).sum()
    print(f"Label disagreements: {len(ties)} ({(ties.label == 'L1').sum()} L1, "
          f"{(ties.label == 'L2').sum()} L2), {ties.evaluation_date.sum()} on evaluation dates, "
          f"{matched_rows} prediction rows matched, {changed_rows} labels changed")
    print(f"Largest change: estimate {(effect.estimate_relabelled_pp - effect.estimate_pp).abs().max():.3f} pp, "
          f"Holm p {(effect.holm_p_relabelled - effect.holm_p).abs().max():.3f}; significance changes: {flips}")
    print(f"Outputs written to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
