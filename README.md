# What Do Technical Features Add to Stock-Trend Classification?

Code, data and saved results for the paper. Every number in the paper can be reproduced from this repository.

## Setup

Linux (Ubuntu, or WSL2 on Windows) with Python 3.12.14 and [uv](https://docs.astral.sh/uv/):

    bash setup.sh

This creates `.venv` with the pinned packages in `requirements.txt`.

## Reproduce

    .venv/bin/python reproduce.py check     # verify data, splits and environment; no fitting
    .venv/bin/python reproduce.py replay    # recompute statistics, tables and figures from saved predictions
    .venv/bin/python reproduce.py smoke     # fit one stock (TSLA) as a quick test
    .venv/bin/python reproduce.py all       # refit all 27,300 models and compare with the saved results
    .venv/bin/python posthoc/run_all.py     # post hoc analyses: Tables VI (k = 10, 20), VIII, XV, label ties

New outputs go to `local_runs/`. Files under `archives/` are checked against SHA-256 manifests,
so `check` stops if any of them is edited.

## Code

| Step | File |
|---|---|
| Labels, features, time splits | `archives/main/research/cross_industry/prepare_inputs.py` |
| LR and XGBoost fitting | `archives/main/research/cross_industry/run_experiment.py` |
| Balanced accuracy, bootstrap, Holm | `archives/main/research/cross_industry/summarize_experiment.py` |
| Matched-input L2 analysis | `archives/supplement/code/` |
| Post hoc analyses | `posthoc/run_all.py` |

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
| Table X | `archives/main/tables/table_05_label_contrasts.csv`, `table_06_secondary_controls.csv` |
| Table XI | `archives/supplement/diagnostics/table_09_supplement_L2_increments.csv`, `table_10_supplement_matched_contrasts.csv` |
| Table XIII | `archives/main/tables/table_S2_block_sensitivity.csv` |
| Table XIV | `archives/supplement/diagnostics/table_D1_supplement_block_sensitivity.csv` |
| Table XV | `posthoc/output/l2_aggregation.csv` |
| Fig. 3 | `archives/supplement/diagnostics/fold_increments.png` |
| Label ties (Section III-A) | `posthoc/output/label_ties.csv`, `posthoc/output/label_tie_effect.csv` |
| Stock-level results | `archives/main/tables/table_S3_asset_effects.csv` |

## Data

Daily prices of 25 U.S. stocks from Yahoo Finance, 22 July 2016 to 22 July 2026, in
`archives/main/research/cross_industry/newdata/`. They are included only so the results can be reproduced.

Predicted probabilities may differ in the seventh decimal across machines. Class predictions and all
reported statistics should not change.
