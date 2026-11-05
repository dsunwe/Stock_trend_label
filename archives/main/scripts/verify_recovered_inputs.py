#!/usr/bin/env python3
"""Read-only verification of recovered frozen inputs; never train or rewrite history.

Usage: python scripts/verify_recovered_inputs.py [PACKAGE_ROOT] --output NEW_REPORT.json
When PACKAGE_ROOT is omitted, use the parent directory of this script's scripts/ directory.
The only write is the explicitly named, previously nonexistent report file.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import sys
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load(path):
    return json.loads(Path(path).read_text())


def check_frozen(study, manifest):
    counts = {}
    for section in ('source_files', 'data_and_audit_files'):
        for relative, recorded in manifest[section].items():
            path = study / relative
            require(path.is_file(), f'Missing frozen file: {relative}')
            require(path.stat().st_size == recorded['bytes'], f'Size mismatch: {relative}')
            require(digest(path) == recorded['sha256'], f'SHA256 mismatch: {relative}')
        counts[section] = len(manifest[section])
    return counts


def runtime_check(study):
    rows = []
    for line in (study / 'requirements.txt').read_text().splitlines():
        if not line.strip():
            continue
        name, expected = line.strip().split('==')
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        rows.append({'package': name, 'expected': expected, 'actual': actual,
                     'matches': actual == expected})
    return {'python': platform.python_version(), 'recorded_python': '3.12.14',
            'python_exact_match': platform.python_version() == '3.12.14',
            'dependencies': rows, 'all_pinned_dependencies_match': all(x['matches'] for x in rows)}


def independent_raw_check(study, assets):
    """Reconstruct delivered fields from source JSON independently, entirely in memory."""
    tz = ZoneInfo('America/New_York')
    fields = ['Date', 'Timestamp', 'SourceOpen', 'SourceHigh', 'SourceLow', 'SourceClose',
              'AdjClose', 'Volume', 'AdjFactor', 'AdjustedOpen', 'AdjustedHigh', 'AdjustedLow',
              'AdjustedClose', 'Dividend', 'SplitRatio']
    count = 0
    per_asset = []
    for asset in assets:
        source_path = study / 'newdata/source_json' / f'{asset}.json'
        payload = load(source_path)
        source = payload['chart']['result'][0]
        quote = source['indicators']['quote'][0]
        adj = source['indicators']['adjclose'][0]['adjclose']
        stamps = source['timestamp']
        require(all(len(quote[k]) == len(stamps) for k in ('open', 'high', 'low', 'close', 'volume')),
                f'Provider array length mismatch: {asset}')
        require(len(adj) == len(stamps), f'Adjusted close length mismatch: {asset}')
        metadata = load(study / 'newdata/source_json' / f'{asset}.metadata.json')
        require(metadata['sha256'] == digest(source_path), f'Source metadata mismatch: {asset}')
        dividends, splits, events = {}, {}, []
        for kind, entries in source.get('events', {}).items():
            for key, event in entries.items():
                day = datetime.fromtimestamp(int(event.get('date', key)), tz).date().isoformat()
                events.append({'kind': kind, 'market_date': day, 'provider_record': event})
                if kind == 'dividends':
                    dividends[day] = dividends.get(day, 0.0) + float(event['amount'])
                elif kind == 'splits':
                    splits[day] = splits.get(day, 1.0) * float(event['numerator']) / float(event['denominator'])
        require(events == load(study / 'newdata/source_json' / f'{asset}.events.json'),
                f'Event extraction mismatch: {asset}')
        with (study / 'newdata/normalized' / f'{asset}.csv').open(newline='') as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == fields, f'Normalized column order mismatch: {asset}')
            recorded = list(reader)
        require(len(recorded) == len(stamps) == 2513, f'Raw row count mismatch: {asset}')
        for i, row in enumerate(recorded):
            day = datetime.fromtimestamp(int(stamps[i]), tz).date().isoformat()
            require(row['Date'] == day and int(row['Timestamp']) == int(stamps[i]),
                    f'Source-date mapping mismatch: {asset}/{i}')
            closing = quote['close'][i]
            factor = adj[i] / closing
            expected = {'SourceOpen': quote['open'][i], 'SourceHigh': quote['high'][i],
                        'SourceLow': quote['low'][i], 'SourceClose': closing,
                        'AdjClose': adj[i], 'Volume': quote['volume'][i], 'AdjFactor': factor,
                        'Dividend': dividends.get(day, 0.0), 'SplitRatio': splits.get(day, 1.0)}
            for field in ('Open', 'High', 'Low', 'Close'):
                expected['Adjusted' + field] = expected['Source' + field] * factor
            for field, value in expected.items():
                require(math.isfinite(float(value)) and float(row[field]) == float(value),
                        f'Normalized numeric field mismatch: {asset}/{day}/{field}')
            count += len(expected) + 2
        per_asset.append({'asset': asset, 'raw_rows': len(stamps), 'event_records': len(events)})
    return {'assets': per_asset, 'fields_checked': count, 'exact_numeric_comparison': True,
            'scope': 'Independent mapping from retained provider JSON, not verification against an external exchange.'}


def reconstruct_models(study, assets, protocol, manifest):
    import pandas as pd
    spec = importlib.util.spec_from_file_location('frozen_prepare_for_verification', study / 'prepare_inputs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    design = load(study / 'newaudit/design_validation.json')
    require(design.get('passed'), 'Frozen design validation was not passed')
    inputs, records, per_asset = {}, {}, []
    for asset in assets:
        # Match the original preparation parser exactly; saved model floats use round-trip parsing.
        source = pd.read_csv(study / 'newdata/normalized' / f'{asset}.csv', parse_dates=['Date'])
        rebuilt = module.prepare(source, protocol)
        model_path = study / 'newdata/model_inputs' / f'{asset}.csv'
        recorded = pd.read_csv(model_path, parse_dates=['Date', 'ActualLabelEnd', 'AdministrativeEnd'],
                               float_precision='round_trip')
        pd.testing.assert_frame_equal(rebuilt, recorded, check_exact=True, check_dtype=False)
        serialized = rebuilt.to_csv(index=False, date_format='%Y-%m-%d', float_format='%.17g').encode()
        rebuilt_hash = hashlib.sha256(serialized).hexdigest()
        require(rebuilt_hash == manifest['data_and_audit_files'][f'newdata/model_inputs/{asset}.csv']['sha256'],
                f'Reconstructed model CSV bytes differ: {asset}')
        scalar_check = module.independent_reconstruction(source, rebuilt)
        split_records = module.build_splits(rebuilt, protocol)
        require(split_records == design['split_definitions'], f'Frozen split records differ: {asset}')
        module.class_counts(rebuilt, split_records)
        inputs[asset] = recorded
        records[asset] = split_records
        per_asset.append({'asset': asset, 'origin_rows': len(rebuilt), 'reconstructed_csv_sha256': rebuilt_hash,
                          'scalar_label_checks': scalar_check['labels_compared'],
                          'label_mismatches': scalar_check['label_mismatches'],
                          'endpoint_mismatches': scalar_check['endpoint_mismatches'],
                          'feature_max_absolute_errors': scalar_check['feature_max_absolute_errors']})
    return inputs, records, {'assets': per_asset, 'all_model_csv_bytes_identical': True,
                            'outer_splits_per_asset': len(next(iter(records.values()))),
                            'inner_splits_per_asset': sum(len(s['inner_splits']) for s in next(iter(records.values()))),
                            'scope': 'Original vectorized preparation plus its separate scalar reconstruction checks; no fitting.'}


def check_ledgers(root, assets, inputs, splits, threshold):
    """Independent CSV-ledger comparison with expected source-input dates and outcomes."""
    expectations = {}
    for asset in assets:
        frame = inputs[asset]
        for split in splits[asset]:
            period = 'development' if split['period'] == 'development_oof' else 'audit'
            fold = split['outer_fold'] or 6
            train = frame.iloc[split['train_origin_indices']]
            majority = {label: int(train[f'Label{label}'].sum() >= len(train) / 2) for label in ('L1', 'L2')}
            for row in frame.iloc[split['test_origin_indices']].itertuples(index=False):
                date = row.Date.strftime('%Y-%m-%d')
                expectations[(asset, period, date)] = {'fold': fold, 'L1': int(row.LabelL1), 'L2': int(row.LabelL2),
                                                       'known': int(row.S > 0), 'majority': majority}
    cells = [(rep, model, label, inp) for rep, labels in (('main', ('L1', 'L2')), ('sensitivity', ('L1',)))
             for model in ('LR', 'XGBoost') for label in labels for inp in ('M0', 'M1')]
    expected_model_groups = {(a, p, *cell) for a in assets for p in ('development', 'audit') for cell in cells}
    expected_context_groups = {(a, p, label, model) for a in assets for p in ('development', 'audit')
                               for label, model in (('L1', 'KnownComponentRule'), ('L1', 'TrainingMajority'), ('L2', 'TrainingMajority'))}
    result = {}
    summary = load(root / 'saved_run/run_summary.json')
    for filename, context in (('all_predictions.csv', False), ('context_predictions.csv', True)):
        path = root / 'saved_run' / filename
        hash_key = 'context_predictions_sha256' if context else 'all_predictions_sha256'
        require(digest(path) == summary[hash_key], f'Saved prediction hash mismatch: {filename}')
        groups = defaultdict(set)
        count = 0
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                count += 1
                asset, period, date, label = row['Asset'], row['Period'], row['Date'], row['Label']
                require(label in ('L1', 'L2'), f'Unexpected label in {filename}')
                key = (asset, period, date)
                require(key in expectations, f'Unexpected ledger origin: {key}')
                expected = expectations[key]
                require(int(row['Fold']) == expected['fold'], f'Fold mismatch: {filename}/{key}')
                require(int(row['Actual']) == expected[label], f'Frozen label mismatch: {filename}/{key}')
                p, predicted = float(row['Probability']), int(row['Prediction'])
                require(math.isfinite(p) and 0 <= p <= 1 and predicted in (0, 1), f'Malformed prediction: {key}')
                require(predicted == int(p >= threshold), f'Threshold mismatch: {key}')
                if context:
                    require(row['Representation'] == row['Input'] == 'context', 'Unexpected context representation')
                    group = (asset, period, label, row['Model'])
                    require(group in expected_context_groups, f'Unexpected context cell: {group}')
                    target = expected['known'] if row['Model'] == 'KnownComponentRule' else expected['majority'][label]
                    require(p == predicted == target, f'Context rule mismatch: {group}/{date}')
                else:
                    group = (asset, period, row['Representation'], row['Model'], label, row['Input'])
                    require(group in expected_model_groups, f'Unexpected model cell: {group}')
                    if row['Representation'] == 'main' and label == 'L2' and row['Input'] == 'M0':
                        require(p == .5 and predicted == 1, f'L2 constant comparator mismatch: {group}/{date}')
                require(date not in groups[group], f'Duplicate prediction: {group}/{date}')
                groups[group].add(date)
        required_groups = expected_context_groups if context else expected_model_groups
        require(set(groups) == required_groups, f'Incomplete cells: {filename}')
        for group, dates in groups.items():
            expected_dates = {d for a, p, d in expectations if a == group[0] and p == group[1]}
            require(dates == expected_dates, f'Incomplete evaluation dates: {group}')
        row_key = 'context_rows' if context else 'prediction_rows'
        require(count == summary[row_key], f'Ledger row count mismatch: {filename}')
        result[filename] = {'rows_checked': count, 'complete_cells': len(groups),
                            'dates_folds_actuals_verified': True, 'threshold_verified': True,
                            'source_based_rules_verified': ['KnownComponentRule', 'TrainingMajority'] if context else ['L2 constant M0'],
                            'sha256': digest(path)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package_root', type=Path, nargs='?', default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--skip-raw-mapping', action='store_true', help='Skip independent raw JSON to normalized-field mapping')
    args = parser.parse_args()
    root = args.package_root.resolve()
    output = args.output.resolve()
    study = root / 'research/cross_industry'
    require(not output.exists(), f'Report already exists; choose a new path: {output}')
    require(not output.is_relative_to(study), 'Output report must not be inside frozen study source/input tree')
    report = {'passed': False, 'started_utc': datetime.now(timezone.utc).isoformat(),
              'package_root': str(root), 'operation': 'read_only_recovered_input_verification',
              'script_sha256': digest(__file__), 'no_model_training': True,
              'limitations': ['No estimator refit or regeneration of fitted-model probabilities.',
                              'No new bootstrap, interval or p-value computation.',
                              'Source JSON is the retained provider snapshot; no external quote verification.',
                              'Historical audit reports are hash-checked and never regenerated.',
                              'The original preparation function is reused; scalar checks are those bundled with the original code.',
                              'No data licensing or public redistribution determination.']}
    try:
        manifest = load(study / 'freeze_manifest.json')
        report['freeze_manifest_sha256'] = digest(study / 'freeze_manifest.json')
        report['frozen_hash_check'] = check_frozen(study, manifest)
        report['runtime'] = runtime_check(study)
        # Only NumPy/Pandas are executed here. Training-only dependencies are inventoried,
        # not imported or required for a read-only input reconstruction.
        numerical = [x for x in report['runtime']['dependencies'] if x['package'] in ('numpy', 'pandas')]
        require(len(numerical) == 2 and all(x['matches'] for x in numerical),
                'NumPy/Pandas must match the original preparation versions')
        if not report['runtime']['all_pinned_dependencies_match']:
            report['limitations'].append('Some original dependencies are missing or differ; this environment is not certified for full training. Only matching NumPy/Pandas are used for reconstruction.')
        require(sys.version_info[:2] == (3, 12), 'Use the recorded Python 3.12 major/minor environment')
        assets = load(study / 'sample_manifest.json')['all_assets']
        require(len(assets) == len(set(assets)) == 25, 'Expected 25 distinct assets')
        protocol = load(study / 'protocol.json')
        if not args.skip_raw_mapping:
            report['raw_normalized_mapping'] = independent_raw_check(study, assets)
        else:
            report['raw_normalized_mapping'] = {'skipped': True}
        inputs, splits, report['model_input_reconstruction'] = reconstruct_models(study, assets, protocol, manifest)
        report['prediction_ledger_validation'] = check_ledgers(root, assets, inputs, splits, protocol['training']['threshold'])
        report['frozen_hash_check_after_verification'] = check_frozen(study, manifest)
        report['passed'] = True
    except Exception as exc:
        report['error'] = {'type': type(exc).__name__, 'message': str(exc)}
    report['completed_utc'] = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed': report['passed'], 'output': str(output), 'error': report.get('error')}, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
