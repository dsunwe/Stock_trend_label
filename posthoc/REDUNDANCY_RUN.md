# Post hoc redundancy analysis

## 1. Design

The protocol was finalized before the formal runs, after a 10-replicate exploratory LR pilot in an unpinned environment. The pilot is excluded from the results. The formal analysis uses the 22 expansion stocks, five development folds and one audit segment, with the archived fitting and tuning procedure for LR and XGBoost.

- **Clustered null, 200 replicates.** Randomize the signs of daily log returns with equal probability, retain their magnitudes and trading volumes, and rebuild prices from the first close. Recompute the features, labels and known component `S` with the archived preparation code. Compare `L1(S+F6)` with `L1(S)` in each replicate.
- **Placebo, 10 seeds.** Keep real `S`, labels and dates. For daily return, five-day momentum and the EMA spread, fit cubic splines on `S` and add back residuals after a circular shift of 250 to `n − 250` trading sessions. Take the sign of the resulting EMA spread. Apply the same shift directly to volatility, drawdown and volume ratio. Compare `L1(S+Z6)` with the archived `L1(S)` and `L1(S+F6)`, using the archived 20-session block draws. The construction changes the time dependence of the first three features. The fidelity CSV records these changes.

## 2. Environment

Use the pinned environment in the [README](../README.md#setup), from the repository root. Leave the runtime and archive checks enabled. Set `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUTF8=1` in the shell. On native Windows, substitute `.\.venv\Scripts\python.exe` for `.venv/bin/python` in each command.

## 3. Run

Run these checks in order. Stop on a failed command or acceptance check.

```bash
.venv/bin/python reproduce.py check
.venv/bin/python -c "import sys; sys.path.insert(0, 'posthoc'); import redundancy_common as rc; print(len(rc.ASSETS), rc.MODELS)"
.venv/bin/python posthoc/redundancy_placebo.py --check-reproduction --assets MSFT KO
.venv/bin/python posthoc/redundancy_null_simulation.py --reps 1 --assets MSFT KO --workers 2 --output local_runs/redundancy_smoke_null
.venv/bin/python posthoc/redundancy_placebo.py --seeds 1 --assets MSFT --workers 1 --output local_runs/redundancy_smoke_placebo
```

The import prints `22 ('LR', 'XGBoost')`. The reproduction check must pass the prediction thresholds below. The smoke runs must produce two null CSVs in `local_runs/redundancy_smoke_null/reps/` and one prediction CSV in `local_runs/redundancy_smoke_placebo/predictions/`.

```bash
.venv/bin/python posthoc/redundancy_null_simulation.py --variant clustered --reps 200
.venv/bin/python posthoc/redundancy_placebo.py --seeds 10
```

The runners check the manifest and existing CSVs before resuming. Use a new output directory when the run settings or runtime differ. New manifests also record the operating system and architecture. Placebo checkpoints are complete when both their prediction and fidelity files pass validation. The reported results use the clustered variant. If a constant-volatility run already exists, pass an unused path via `--constant-dir` to exclude it.

```bash
.venv/bin/python posthoc/redundancy_analysis.py --check-only
.venv/bin/python posthoc/redundancy_analysis.py
```

`--check-only` verifies the manifests and complete checkpoint sets without writing summary tables.

The scripts write per-task files and manifests to `local_runs/`. The summary writes [redundancy_summary.md](output/redundancy_summary.md) and six `redundancy_*.csv` tables to `posthoc/output/`.

## 4. Acceptance

- `local_runs/redundancy_placebo/reproduction_check.json` reports `passed: true`, zero class prediction mismatches, and maximum absolute probability difference below `1e-6`.
- `local_runs/redundancy_null_clustered/reps/` contains 4,400 CSVs. The `predictions/` and `fidelity/` directories under `local_runs/redundancy_placebo/` each contain 220 CSVs.
- The `delta_F6 (archive check)` rows in `redundancy_placebo_tests.csv` match these BA changes to within 0.001 percentage points.

| Evaluation | LR | XGBoost |
|---|---:|---:|
| Development pooled | −1.047 | −0.596 |
| Development fold-averaged | −0.661 | −0.546 |
| Audit | −0.145 | −0.095 |

- The `BA_dev_pooled` rows in `redundancy_null_summary.csv` match those same development pooled changes. Both `null_M0_level` values are between 0.69 and 0.71.

## 5. Interpretation

The primary outcome is development pooled balanced accuracy. Audit results are descriptive and remain in the Holm family. Fold-averaged balanced accuracy and ROC-AUC are sensitivity analyses.

An observed change inside the central 95% null range with Holm-adjusted Monte Carlo `p ≥ 0.05` is compatible with pure redundancy. Report the ratio of the null mean to the observed change and the interval for observed minus expected change. When that interval extends beyond ±0.5 percentage points, an additional effect of that size remains possible. Significant negative or positive deviations indicate additional harm or benefit in this comparison.

The placebo corroborates this result when its increment is significantly negative and the interval for `BA(S+F6) − BA(S+Z6)` contains zero. A significant negative or positive difference indicates additional harm or benefit. Report disagreements between the two tests.
