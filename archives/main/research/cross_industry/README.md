# Fixed 25-stock cross-industry extension

This stage fixes the 25-asset sample and analysis design, acquires one common
Yahoo daily-price snapshot, and checks the data before any new models are fitted.
The original AAPL, NVDA and TSLA remain part of the new experiment. Report the
complete 25-stock sample, the original three, and the additional 22 separately.

## Files

- `sample_manifest.json`: the user-approved stock list and reporting groups.
- `protocol.json`: the fixed labels, six technical features, LR/XGBoost grids,
  forward temporal evaluation and paired statistical comparisons.
- `methodology_notes.md`: a plain-language Chinese explanation.
- `fetch_data.py`: reproducible downloader; preserves raw responses and reuses
  complete cached downloads unless explicitly refreshed.
- `validate_data.py`: independent source-to-table, calendar and consistency checks.
- `prepare_inputs.py`: builds common model inputs and validates label/time boundaries.
- `build_data_report.py`: creates the Chinese readiness report and private data archive.
- `corporate_action_sources.json`: issuer/SEC sources for the nine recorded splits.
- `data_readiness.json`: final data acceptance decision and residual limitations.
- `freeze_manifest.json`: frozen data/design/source hashes, without raw quote data.

## Execution order

From the repository root, using a Python environment with `requirements.txt`:

```bash
python research/cross_industry/fetch_data.py
python research/cross_industry/validate_data.py
python research/cross_industry/prepare_inputs.py
```

Raw responses, normalized prices and prepared inputs are under `newdata/`;
detailed audit records are under `newaudit/`. Both directories are ignored by
Git. Public API availability does not establish redistribution rights. A later
download can differ from this frozen snapshot; never silently reuse its new
contents under the old hashes.

## Interpretation

The main analysis uses the provider's split-adjusted Close, without dividend
total-return adjustment, and provider-delivered Volume. Do not apply split
factors a second time. AdjClose and event records are retained for diagnostics.
Every feature for all 25 stocks is reconstructed from this common provider.

Validation establishes preservation, transformation, session alignment and
internal consistency. It does not independently certify every historical trade
or volume count. The downloaded three original stocks show some vendor/snapshot
volume differences; this does not establish which provider is correct.

The fixed sample is purposive and consists of surviving stocks. It does not
represent the entire US market. Existing historical periods are not a new
prospectively untouched holdout. No fitted-model results are part of this stage;
the implementation of the training/statistics engine is the next stage.
