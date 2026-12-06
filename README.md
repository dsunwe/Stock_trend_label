# What Do Technical Features Add to Stock-Trend Classification?

Code, archived data and saved results for the paper. Use the checks below to verify the frozen inputs,
replay statistics from saved predictions, or refit the models.

## Setup

On Ubuntu or WSL2, install Git and [uv](https://docs.astral.sh/uv/), then run the following command from the repository root.

```bash
bash setup.sh
```

Setup provisions Python 3.12.14, installs the pinned packages in `requirements.txt`, and runs the
environment and archive checks.

For the environment check and post hoc analyses on native Windows, run these commands in PowerShell.

```powershell
uv venv --python 3.12.14 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe reproduce.py check
```

Use `.\.venv\Scripts\python.exe` in place of `.venv/bin/python` for the post hoc commands.
If `uv` cannot create its managed Python link, pass the full path to a CPython 3.12.14 executable
to `uv venv --python`.
Use the Linux setup for `reproduce.py replay`, `smoke` and `all`. If an existing checkout has a
frozen-file hash mismatch after Git converted its line endings, start with a fresh checkout.

## Reproduce

    .venv/bin/python reproduce.py check     # verify data, splits and environment; no fitting
    .venv/bin/python reproduce.py replay    # recompute statistics, tables and figures from saved predictions
    .venv/bin/python reproduce.py smoke     # fit one stock (TSLA) as a quick test
    .venv/bin/python reproduce.py all       # run 27,300 fits and compare with the saved results
    .venv/bin/python posthoc/run_all.py     # post hoc analyses: Tables VI (k = 10, 20), VIII, XV, label ties
    .venv/bin/python posthoc/fold_average_sensitivity.py   # fold-averaged tests: Table XII
    .venv/bin/python posthoc/roc_auc_increments.py         # ROC-AUC increments: Appendix C, Table XVI

`reproduce.py` writes to `local_runs/` and verifies `archives/` against SHA-256 manifests.
Use distinct `--work-dir` paths for concurrent refits. Post hoc summary tables are in `posthoc/output/`.

See the [redundancy analysis guide](posthoc/REDUNDANCY_RUN.md) for the simulation, placebo tests
and acceptance checks.

## Code

| Step | File |
|---|---|
| Labels, features, time splits | `archives/main/research/cross_industry/prepare_inputs.py` |
| LR and XGBoost fitting | `archives/main/research/cross_industry/run_experiment.py` |
| Balanced accuracy, bootstrap, Holm | `archives/main/research/cross_industry/summarize_experiment.py` |
| Matched-input L2 analysis | `archives/supplement/code/` |
| Post hoc analyses | `posthoc/run_all.py`, `posthoc/fold_average_sensitivity.py`, `posthoc/roc_auc_increments.py` |

## Results

File names in `archives/` predate the paper's table numbering.

| Paper | File |
|---|---|
| Table II | `archives/main/tables/table_01_sample.csv` |
| Table III | `archives/main/tables/table_02_temporal_folds.csv` |
| Table VI | `archives/main/tables/table_03_baselines.csv`; k = 10, 20: `posthoc/output/sma_rule_by_window.csv` |
| Table VII, Fig. 2 | `archives/main/tables/table_04_primary_increments.csv`, `archives/main/figures/figure1_primary_increments.png` |
| Table VIII | `posthoc/output/redundancy_with_S.csv` |
| Table IX | `archives/main/tables/table_S1_all_reporting_sets.csv` |
| Table X | `archives/main/tables/table_05_label_contrasts.csv`, `archives/main/tables/table_06_secondary_controls.csv` |
| Table XI | `archives/supplement/diagnostics/table_09_supplement_L2_increments.csv`, `archives/supplement/diagnostics/table_10_supplement_matched_contrasts.csv` |
| Table XII | `posthoc/output/fold_average_sensitivity.csv` |
| Table XIV | `archives/main/tables/table_S2_block_sensitivity.csv`, `archives/supplement/diagnostics/table_D1_supplement_block_sensitivity.csv` |
| Table XV | `posthoc/output/l2_aggregation.csv` |
| Table XVI (Appendix C) | `posthoc/output/roc_auc_increments.csv`, `posthoc/output/roc_auc_levels.csv` |
| Fig. 3 | `archives/supplement/diagnostics/fold_increments.png` |
| Fold class shares (Section IV-G) | `posthoc/output/fold_class_balance.csv` |
| Label ties (Section III-A) | `posthoc/output/label_ties.csv`, `posthoc/output/label_tie_effect.csv` |
| Stock-level results | `archives/main/tables/table_S3_asset_effects.csv` |
| Post hoc redundancy analysis | [`posthoc/output/redundancy_summary.md`](posthoc/output/redundancy_summary.md), `posthoc/output/redundancy_*.csv` |

## Data

Daily prices of 25 U.S. stocks from Yahoo Finance, 22 July 2016 to 22 July 2026, in
`archives/main/research/cross_industry/newdata/`. See the archived [data notes](archives/main/research/cross_industry/README.md#execution-order) for data provenance and redistribution considerations.

Use the comparison reports to quantify differences across machines. The replay of saved predictions
checks statistical tables at an absolute tolerance of `1e-12`.
