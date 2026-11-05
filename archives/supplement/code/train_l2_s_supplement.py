#!/usr/bin/env python3
"""Isolated L2 S-control supplemental adapter. Default action is NON-TRAINING preflight.

Training additionally requires --execute, a frozen protocol/implementation/runtime,
and a new or exactly matching output directory. The original experiment is read-only.
Only frozen prepare_inputs.py helpers are imported; run_experiment.py is never run.
The estimator/fit logic below follows that recorded source with explicit L2 S input.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings

sys.dont_write_bytecode = True
THREAD_NAMES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
FEATURES = ['Daily_Return', 'Momentum_5', 'EMA8_13_State', 'Volatility_20', 'Drawdown', 'Volume_Ratio']
REPRESENTATION = 'supplement_L2_S'
DATE_COLUMNS = ['Date', 'ActualLabelEnd', 'AdministrativeEnd']
PREDICTION_COLUMNS = ['Asset', 'Period', 'Fold', 'Label', 'Model', 'Representation', 'Input',
                      'Date', 'Actual', 'Probability', 'Prediction']
_SCI = None


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, replace=False):
    path = Path(path)
    require(replace or not path.exists(), f'Refusing to overwrite existing file: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    require(not temp.exists(), f'Unexpected interrupted temporary file: {temp}')
    with temp.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    temp.replace(path)


def configure_threads():
    for name in THREAD_NAMES:
        os.environ[name] = '1'


def frame_libraries():
    # No sklearn/XGBoost import is needed to validate schema, S mapping or boundaries.
    import numpy as np
    import pandas as pd
    return np, pd


def training_libraries():
    global _SCI
    if _SCI is None:
        configure_threads()
        import joblib
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.utils.class_weight import compute_sample_weight
        from xgboost import XGBClassifier
        _SCI = dict(joblib=joblib, ConvergenceWarning=ConvergenceWarning,
                    SimpleImputer=SimpleImputer, LogisticRegression=LogisticRegression,
                    balanced_accuracy_score=balanced_accuracy_score, Pipeline=Pipeline,
                    StandardScaler=StandardScaler, compute_sample_weight=compute_sample_weight,
                    XGBClassifier=XGBClassifier)
    return _SCI


def safe_relative(base, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and '..' not in relative.parts, f'Unsafe manifest path: {relative}')
    path = (base / relative).resolve()
    require(path.is_relative_to(base.resolve()), f'Manifest path escapes its root: {relative}')
    return path


def verify_record(path, expected, label):
    require(path.is_file(), f'Missing {label}: {path}')
    if isinstance(expected, str):
        expected = {'sha256': expected}
    if 'bytes' in expected:
        require(path.stat().st_size == expected['bytes'], f'Size mismatch: {label}')
    require(sha256(path) == expected['sha256'], f'SHA256 mismatch: {label}')


def verify_reference(reference, protocol):
    study = reference / 'research/cross_industry'
    recorded = protocol['reference_package']['source_fingerprints_sha256']
    for relative, value in recorded.items():
        verify_record(safe_relative(reference, relative), value, relative)
    freeze = read_json(study / 'freeze_manifest.json')
    counts = {}
    for section in ('source_files', 'data_and_audit_files'):
        for relative, record in freeze[section].items():
            verify_record(safe_relative(study, relative), record, relative)
        counts[section] = len(freeze[section])
    require(counts == {'source_files': 12, 'data_and_audit_files': 181}, 'Unexpected original frozen-file coverage')
    require(read_json(study / 'newaudit/design_validation.json')['passed'] is True, 'Original design audit did not pass')
    require(read_json(study / 'data_readiness.json')['data_accepted'] is True, 'Original data was not accepted')
    return {'reference_fingerprints': recorded, 'original_frozen_counts': counts,
            'original_freeze_sha256': sha256(study / 'freeze_manifest.json'),
            'model_inputs': {a: freeze['data_and_audit_files'][f'newdata/model_inputs/{a}.csv']
                             for a in protocol['sample']['all_assets']}}


def environment_record(protocol):
    expected = dict(line.split('==') for line in protocol['environment']['requirements_exact'])
    packages, mismatches = {}, []
    for name, wanted in expected.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        packages[name] = actual
        if actual != wanted:
            mismatches.append(f'{name}: {actual!r} != {wanted!r}')
    if platform.python_version() != protocol['environment']['python']:
        mismatches.append(f'Python: {platform.python_version()} != {protocol["environment"]["python"]}')
    return {'python': platform.python_version(), 'packages': packages, 'platform': platform.platform(),
            'thread_environment': {n: os.environ.get(n) for n in THREAD_NAMES},
            'expected_packages': expected, 'mismatches': mismatches, 'matches': not mismatches}


def verify_protocol_shape(protocol, reference):
    original = read_json(reference / 'research/cross_industry/protocol.json')
    sample = read_json(reference / 'research/cross_industry/sample_manifest.json')
    matrix = protocol['new_model_matrix']
    require(matrix['label'] == 'L2' and matrix['representation_id'] == REPRESENTATION, 'Wrong supplemental label/representation')
    require(matrix['models'] == ['LR', 'XGBoost'], 'Only frozen LR/XGBoost model order is allowed')
    require(matrix['input_sets'] == {'M0': ['S'], 'M1': ['S', *FEATURES]}, 'The supplement must use real S and exact feature order')
    require(matrix['both_inputs_are_new_fits'] and matrix['no_spline_or_logvolatility_control'], 'Wrong new-fit/control configuration')
    require(protocol['sample']['all_assets'] == sample['all_assets'] and len(sample['all_assets']) == 25, 'Sample changed')
    require(protocol['sample']['original_assets'] == sample['original_assets'], 'Original group changed')
    require(protocol['sample']['additional_assets'] == sample['expansion_assets'], 'Additional group changed')
    require(protocol['calendar_design'] == original['calendar_design'], 'Supplemental calendar differs from original')
    require(protocol['data_and_labels']['labels'] == original['labels'], 'Outcome definitions differ from frozen original')
    for model in ('LR', 'XGBoost'):
        for key in ('candidates', 'fixed'):
            require(protocol['training'][model][key] == original['training'][model][key], f'{model} {key} changed')
        require(len(protocol['training'][model]['candidates']) == 4, 'Exactly four candidates are required')
    require(protocol['training']['threshold'] == original['training']['threshold'] == .5, 'Threshold changed')
    require(protocol['training']['seed'] == original['training']['seed'] == 42, 'Seed changed')
    expected = {'assets': 25, 'outer_tasks_per_asset': 6, 'algorithms': 2, 'new_inputs_per_algorithm': 2,
                'tuned_tasks': 600, 'candidates_per_task': 4, 'inner_folds': 3, 'fits_per_task': 13,
                'total_new_fits': 7800, 'LR_new_fits': 3900, 'XGBoost_new_fits': 3900,
                'new_constant_tasks': 0, 'L1_refits': 0, 'new_prediction_rows': 165600, 'new_metric_cells': 200}
    for key, value in expected.items():
        require(protocol['planned_fit_budget'][key] == value, f'Budget mismatch: {key}')
    return original


def import_preparation(reference):
    path = reference / 'research/cross_industry/prepare_inputs.py'
    spec = importlib.util.spec_from_file_location('supplement_frozen_prepare', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.FEATURES == FEATURES, 'Original feature names/order differ')
    return module


def raw_input(frame, input_set):
    np, _ = frame_libraries()
    require(input_set in ('M0', 'M1'), 'Only M0/M1 accepted')
    columns = ['S'] if input_set == 'M0' else ['S', *FEATURES]
    result = frame.loc[:, columns].copy()
    require(np.array_equal(result['S'].to_numpy(), frame['S'].to_numpy()), 'S input mapping changed')
    require(not np.isinf(result.to_numpy(float)).any() and not result.isna().all(axis=0).any(), 'Invalid input column')
    return result


def load_frames_and_splits(reference, protocol, preparation):
    np, pd = frame_libraries()
    frames, all_splits, reports = {}, {}, []
    recorded = read_json(reference / 'research/cross_industry/newaudit/design_validation.json')['split_definitions']
    calendar = None
    for asset in protocol['sample']['all_assets']:
        frame = pd.read_csv(reference / 'research/cross_industry/newdata/model_inputs' / f'{asset}.csv',
                            parse_dates=DATE_COLUMNS, float_precision='round_trip')
        require(len(frame) == 2457, f'Origin count mismatch: {asset}')
        require(frame.Phase.value_counts().to_dict() == {'development': 2045, 'retrospective_audit': 406, 'boundary_purge': 6},
                f'Phase counts mismatch: {asset}')
        require(frame.Date.is_monotonic_increasing and not frame.Date.duplicated().any(), f'Invalid date order: {asset}')
        require(np.isfinite(frame[['S', 'S_L2', *FEATURES, 'LabelL1', 'LabelL2']].to_numpy(float)).all(), f'Nonfinite frozen input: {asset}')
        require(frame.S_L2.eq(0).all() and frame.S.ne(0).any(), f'Cannot distinguish real S from zero S_L2: {asset}')
        for input_set in ('M0', 'M1'):
            x = raw_input(frame, input_set)
            require(x.columns.tolist() == protocol['new_model_matrix']['input_sets'][input_set], 'Input schema mismatch')
        records = preparation.build_splits(frame, protocol)
        require(records == recorded, f'Frozen temporal split mismatch: {asset}')
        preparation.class_counts(frame, records)
        dates = frame[DATE_COLUMNS + ['Phase']]
        if calendar is None:
            calendar = dates.copy()
        require(dates.equals(calendar), f'Common calendar mismatch: {asset}')
        normalized = []
        for split in records:
            split = dict(split)
            split['period'] = 'development' if split['period'] == 'development_oof' else 'audit'
            split['fold'] = split['outer_fold'] or 6
            normalized.append(split)
        frames[asset], all_splits[asset] = frame, normalized
        reports.append({'asset': asset, 'rows': len(frame), 'outer_splits': len(records),
                        'inner_splits': sum(len(s['inner_splits']) for s in records),
                        'S_nonzero_rows': int(frame.S.ne(0).sum()), 'input_columns': protocol['new_model_matrix']['input_sets']})
    return frames, all_splits, reports


def enumerate_tasks(protocol, splits):
    return [dict(asset=a, period=s['period'], fold=s['fold'], label='L2', representation=REPRESENTATION,
                 model=m, input=i) for a in protocol['sample']['all_assets'] for s in splits[a]
            for m in protocol['new_model_matrix']['models'] for i in ('M0', 'M1')]


def task_id(task):
    return '__'.join([task['asset'], task['period'], f'f{task["fold"]}', task['label'], task['model'], task['representation'], task['input']])


def verify_supplement_freeze(protocol_path, protocol, freeze_path):
    blockers = []
    if not protocol['status'].get('protocol_frozen') or not protocol['status'].get('frozen_utc'):
        blockers.append('Supplemental protocol is not timestamp-frozen')
    if freeze_path is None or not freeze_path.is_file():
        blockers.append('Supplemental freeze manifest is absent')
        return None, blockers
    manifest = read_json(freeze_path)
    root = freeze_path.parent.resolve()
    require(manifest['protocol_sha256'] == sha256(protocol_path), 'Supplemental protocol hash mismatch')
    require(safe_relative(root, manifest['protocol_path']) == protocol_path.resolve(), 'Freeze points to a different protocol path')
    require(manifest.get('protocol_frozen') is True and bool(manifest.get('frozen_utc')), 'Supplement freeze not finalized')
    require(manifest['frozen_utc'] == protocol['status']['frozen_utc'], 'Protocol and freeze timestamps differ')
    frozen_time = datetime.fromisoformat(manifest['frozen_utc'].replace('Z', '+00:00'))
    require(frozen_time.tzinfo is not None and frozen_time <= datetime.now(timezone.utc), 'Invalid freeze timestamp')
    own = Path(__file__).resolve()
    covered = set()
    for relative, record in manifest['implementation_files'].items():
        path = safe_relative(root, relative)
        verify_record(path, record, relative)
        covered.add(path)
    require(own in covered and own.with_name('preflight_l2_s_supplement.py') in covered,
            'Both supplemental training/preflight implementations must be frozen')
    expected_packages = dict(line.split('==') for line in protocol['environment']['requirements_exact'])
    require(manifest['environment']['python'] == protocol['environment']['python'] and
            manifest['environment']['packages'] == expected_packages, 'Freeze runtime specification differs from protocol')
    return {'manifest_sha256': sha256(freeze_path), 'implementation_files': manifest['implementation_files'],
            'frozen_utc': manifest['frozen_utc'], 'environment': manifest['environment']}, blockers


def inspect_preflight(reference, protocol_path, freeze_path=None, output_dir=None):
    configure_threads()
    reference, protocol_path = reference.resolve(), protocol_path.resolve()
    freeze_path = freeze_path.resolve() if freeze_path else None
    protocol = read_json(protocol_path)
    if output_dir is not None:
        output_dir = output_dir.resolve()
        require(not output_dir.is_relative_to(reference) and not reference.is_relative_to(output_dir), 'Run output overlaps the reference package')
        require(not protocol_path.is_relative_to(output_dir), 'Run output contains protocol source')
        require(freeze_path is None or not freeze_path.is_relative_to(output_dir), 'Run output contains freeze source')
    original = verify_protocol_shape(protocol, reference)
    reference_identity = verify_reference(reference, protocol)
    environment = environment_record(protocol)
    # Missing training dependencies do not stop read-only shape/date checks.
    for required in ('numpy', 'pandas'):
        require(environment['packages'][required] == environment['expected_packages'][required],
                f'Preflight requires the recorded {required} version')
    preparation = import_preparation(reference)
    frames, splits, reports = load_frames_and_splits(reference, protocol, preparation)
    tasks = enumerate_tasks(protocol, splits)
    require(len(tasks) == len({task_id(t) for t in tasks}) == 600, 'Supplement must contain exactly 600 unique tuned tasks')
    predicted_rows = sum(len(s['test_origin_indices']) * 4 for records in splits.values() for s in records)
    require(predicted_rows == 165600, 'Supplement prediction budget differs')
    supplement_freeze, blockers = verify_supplement_freeze(protocol_path, protocol, freeze_path)
    blockers.extend(environment['mismatches'])
    files = {Path(__file__).name: sha256(__file__)}
    sibling = Path(__file__).with_name('preflight_l2_s_supplement.py')
    if sibling.is_file():
        files[sibling.name] = sha256(sibling)
    identity = {'protocol_sha256': sha256(protocol_path), 'supplement_freeze': supplement_freeze,
                'reference': reference_identity, 'implementation_sha256': files, 'runtime': environment}
    require(verify_reference(reference, protocol) == reference_identity, 'Reference changed during preflight')
    report = {'created_utc': now(), 'checks_passed': True, 'training_ready': not blockers,
              'blockers': blockers, 'new_model_fits_performed': 0, 'reference_package': str(reference),
              'protocol_path': str(protocol_path), 'freeze_manifest_path': str(freeze_path) if freeze_path else None,
              'run_fingerprint': canonical_hash(identity), 'identity': identity, 'assets': reports,
              'task_count': 600, 'planned_fit_count': 7800, 'planned_prediction_rows': 165600,
              'planned_metric_cells': 200, 'preprocessing_contract':
              'Implementation constructs train-only median imputation and LR scaling; fitted-state checks execute only in a later authorized fit.',
              'limits': ['No estimator was fitted, scored or serialized by preflight.',
                         'Preflight does not validate LR convergence or saved-estimator replay before models exist.',
                         'Post-hoc retrospective status and original result families are unchanged.']}
    return report, protocol, frames, splits, tasks


def make_estimator(task, candidate, protocol):
    lib = training_libraries()
    steps = [('imputer', lib['SimpleImputer'](strategy='median'))]
    settings = dict(protocol['training'][task['model']]['fixed'], **candidate)
    if task['model'] == 'LR':
        steps += [('scaler', lib['StandardScaler']()),
                  ('estimator', lib['LogisticRegression'](**settings, class_weight='balanced'))]
    else:
        steps.append(('estimator', lib['XGBClassifier'](**settings)))
    return lib['Pipeline'](steps)


def fit_pipeline(task, candidate, frame, indices, protocol):
    np, _ = frame_libraries()
    lib = training_libraries()
    train = frame.iloc[indices]
    x, y = raw_input(train, task['input']), train.LabelL2.to_numpy(int)
    counts = np.bincount(y, minlength=2)
    require(len(counts) == 2 and (counts > 0).all(), 'Both training classes are required')
    estimator = make_estimator(task, candidate, protocol)
    fit_args = {'estimator__sample_weight': lib['compute_sample_weight']('balanced', y)} if task['model'] == 'XGBoost' else {}
    started = time.monotonic()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        estimator.fit(x, y, **fit_args)
    require(not any(issubclass(w.category, lib['ConvergenceWarning']) for w in captured), 'LR convergence warning')
    require(np.array_equal(estimator.classes_, [0, 1]), 'Unexpected fitted classes')
    imputer = estimator.named_steps['imputer']
    require(np.allclose(imputer.statistics_, np.nanmedian(x.to_numpy(), axis=0), rtol=1e-12, atol=1e-12), 'Imputer boundary failure')
    record = {'train_count': len(train), 'train_start': train.Date.iloc[0].strftime('%Y-%m-%d'),
              'train_end': train.Date.iloc[-1].strftime('%Y-%m-%d'),
              'max_train_actual_label_end': train.ActualLabelEnd.max().strftime('%Y-%m-%d'),
              'max_train_administrative_end': train.AdministrativeEnd.max().strftime('%Y-%m-%d'),
              'train_date_sha256': hashlib.sha256('\n'.join(train.Date.dt.strftime('%Y-%m-%d')).encode()).hexdigest(),
              'class_counts': counts.tolist(), 'class_weights': (len(train)/(2*counts)).tolist(),
              'input_columns': x.columns.tolist(), 'imputer_statistics': imputer.statistics_.tolist(),
              'warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in captured],
              'seconds': time.monotonic()-started}
    if task['model'] == 'LR':
        scaler = estimator.named_steps['scaler']
        require(np.allclose(scaler.mean_, imputer.transform(x).mean(axis=0), rtol=1e-12, atol=1e-12), 'Scaler boundary failure')
        record.update(scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                      n_iter=estimator.named_steps['estimator'].n_iter_.tolist())
        require(max(record['n_iter']) < protocol['training']['LR']['fixed']['max_iter'], 'LR reached iteration ceiling')
    else:
        record['boosted_rounds'] = estimator.named_steps['estimator'].get_booster().num_boosted_rounds()
        require(record['boosted_rounds'] == protocol['training']['XGBoost']['fixed']['n_estimators'], 'Unexpected boosted rounds')
    return estimator, record


def probability(estimator, x):
    np, _ = frame_libraries()
    p = estimator.predict_proba(x)[:, 1].astype(float)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid probability score')
    return p


def validate_task_predictions(frame, task, test, threshold):
    np, _ = frame_libraries()
    require(frame.columns.tolist() == PREDICTION_COLUMNS and len(frame) == len(test), 'Task prediction schema/count mismatch')
    fixed = {'Asset': task['asset'], 'Period': task['period'], 'Fold': task['fold'], 'Label': 'L2',
             'Model': task['model'], 'Representation': REPRESENTATION, 'Input': task['input']}
    for name, value in fixed.items():
        require(frame[name].eq(value).all(), f'Task prediction identity mismatch: {name}')
    require(frame.Date.tolist() == test.Date.dt.strftime('%Y-%m-%d').tolist(), 'Task dates mismatch')
    require(np.array_equal(frame.Actual.to_numpy(), test.LabelL2.to_numpy()), 'Task labels mismatch')
    require(frame.Actual.nunique() == 2, 'Evaluation must have both classes')
    p = frame.Probability.to_numpy(float)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Task probabilities invalid')
    require(np.array_equal(frame.Prediction.to_numpy(), (p >= threshold).astype(int)), 'Task threshold mismatch')


def cached_metadata(directory, task, fingerprint, input_hash, test, protocol, replay=True):
    np, pd = frame_libraries()
    if not directory.exists():
        return None
    meta_path = directory / 'metadata.json'
    require(meta_path.is_file(), f'Incomplete checkpoint; use a new versioned run directory: {directory}')
    meta = read_json(meta_path)
    require(meta.get('complete') is True and meta['task'] == task and meta['run_fingerprint'] == fingerprint,
            f'Incompatible checkpoint: {directory}')
    require(meta['input_sha256'] == input_hash and meta['fit_count'] == 13 and meta['replay_exact'] is True,
            f'Checkpoint input/fit provenance mismatch: {directory}')
    for name, key in [('model.joblib', 'model_sha256'), ('predictions.csv', 'predictions_sha256')]:
        verify_record(directory / name, meta[key], str(directory / name))
    predictions = pd.read_csv(directory / 'predictions.csv', float_precision='round_trip')
    validate_task_predictions(predictions, task, test, protocol['training']['threshold'])
    if replay:
        model = training_libraries()['joblib'].load(directory / 'model.joblib')
        require(np.array_equal(probability(model, raw_input(test, task['input'])), predictions.Probability.to_numpy()),
                f'Cached estimator does not replay: {directory}')
    return meta


def run_task(task, protocol, frame, split, output, fingerprint, input_hash):
    np, pd = frame_libraries()
    directory = output / 'tasks' / task_id(task)
    test = frame.iloc[split['test_origin_indices']]
    cached = cached_metadata(directory, task, fingerprint, input_hash, test, protocol)
    if cached is not None:
        return {'task_id': task_id(task), 'cached': True, 'new_fits': 0}
    directory.mkdir(parents=True, exist_ok=False)
    meta = {'task': task, 'run_fingerprint': fingerprint, 'started_utc': now(), 'complete': False,
            'input_sha256': input_hash, 'input_file': f'newdata/model_inputs/{task["asset"]}.csv',
            'split_record': {k: v for k, v in split.items() if k != 'inner_splits'},
            'inner_split_records': split['inner_splits'], 'threshold': protocol['training']['threshold']}
    records = []
    for index, candidate in enumerate(protocol['training'][task['model']]['candidates']):
        scores, fits = [], []
        for inner in split['inner_splits']:
            fitted, fit_record = fit_pipeline(task, candidate, frame, inner['train_origin_indices'], protocol)
            validation = frame.iloc[inner['test_origin_indices']]
            require(validation.LabelL2.nunique() == 2, 'Inner validation must contain both classes')
            p = probability(fitted, raw_input(validation, task['input']))
            scores.append(float(training_libraries()['balanced_accuracy_score'](validation.LabelL2, p >= protocol['training']['threshold'])))
            fits.append(fit_record)
        records.append({'index': index, 'parameters': candidate, 'fold_scores': scores,
                        'mean_score': float(np.mean(scores)), 'fit_records': fits})
    best = max(r['mean_score'] for r in records)
    selected = next(r for r in records if r['mean_score'] >= best - 1e-12)
    estimator, final_fit = fit_pipeline(task, selected['parameters'], frame, split['train_origin_indices'], protocol)
    p = probability(estimator, raw_input(test, task['input']))
    joblib = training_libraries()['joblib']
    temp = directory / 'model.joblib.tmp'
    joblib.dump(estimator, temp, compress=3)
    temp.replace(directory / 'model.joblib')
    replay = probability(joblib.load(directory / 'model.joblib'), raw_input(test, task['input']))
    require(np.array_equal(p, replay), f'Serialized estimator replay mismatch: {task_id(task)}')
    prediction = pd.DataFrame({'Asset': task['asset'], 'Period': task['period'], 'Fold': task['fold'],
                              'Label': 'L2', 'Model': task['model'], 'Representation': REPRESENTATION,
                              'Input': task['input'], 'Date': test.Date.dt.strftime('%Y-%m-%d').to_numpy(),
                              'Actual': test.LabelL2.to_numpy(int), 'Probability': p,
                              'Prediction': (p >= protocol['training']['threshold']).astype(int)})[PREDICTION_COLUMNS]
    validate_task_predictions(prediction, task, test, protocol['training']['threshold'])
    temp = directory / 'predictions.csv.tmp'
    prediction.to_csv(temp, index=False, float_format='%.17g')
    temp.replace(directory / 'predictions.csv')
    meta.update(candidates=records, selected_candidate_index=selected['index'], selected_parameters=selected['parameters'],
                final_fit=final_fit, fit_count=13, model_sha256=sha256(directory / 'model.joblib'), replay_exact=True,
                prediction_rows=len(prediction), predictions_sha256=sha256(directory / 'predictions.csv'),
                completed_utc=now(), complete=True)
    write_json(directory / 'metadata.json', meta)
    return {'task_id': task_id(task), 'cached': False, 'new_fits': 13}


def collect(output, tasks, fingerprint, frames, splits, protocol, identity):
    _, pd = frame_libraries()
    chunks, fits = [], 0
    for task in tasks:
        split = next(s for s in splits[task['asset']] if s['period'] == task['period'] and s['fold'] == task['fold'])
        test = frames[task['asset']].iloc[split['test_origin_indices']]
        directory = output / 'tasks' / task_id(task)
        meta = cached_metadata(directory, task, fingerprint, identity['reference']['model_inputs'][task['asset']]['sha256'], test, protocol, replay=False)
        require(meta is not None, 'Cannot collect partial task set')
        fits += meta['fit_count']
        chunks.append(pd.read_csv(directory / 'predictions.csv', float_precision='round_trip'))
    ledger = pd.concat(chunks, ignore_index=True).sort_values(PREDICTION_COLUMNS[:8]).reset_index(drop=True)
    require(len(tasks) == 600 and fits == 7800 and len(ledger) == 165600, 'Incomplete supplemental task/fit/prediction matrix')
    require(not ledger.duplicated(PREDICTION_COLUMNS[:8]).any(), 'Duplicate supplemental prediction identity')
    require(ledger.groupby(['Asset', 'Period', 'Model', 'Input']).ngroups == 200, 'Supplemental metric cells incomplete')
    serialized = ledger.to_csv(index=False, float_format='%.17g').encode()
    ledger_hash = hashlib.sha256(serialized).hexdigest()
    path = output / 'all_predictions.csv'
    if path.exists():
        require(sha256(path) == ledger_hash, 'Existing aggregate ledger differs from exact completed checkpoints')
    else:
        with path.open('xb') as stream:
            stream.write(serialized)
    summary = {'completed_utc': now(), 'complete_all_25': True, 'complete_for_requested_assets': True,
               'assets': protocol['sample']['all_assets'], 'tasks': 600, 'tuned_tasks': 600, 'constant_tasks': 0,
               'total_fit_count': 7800, 'prediction_rows': 165600, 'metric_cells': 200,
               'run_fingerprint': fingerprint, 'all_predictions_sha256': ledger_hash,
               'protocol_sha256': identity['protocol_sha256'],
               'freeze_manifest_sha256': identity['supplement_freeze']['manifest_sha256'],
               'representation': REPRESENTATION, 'label': 'L2', 'L1_refits': 0}
    summary_path = output / 'run_summary.json'
    if summary_path.exists():
        old = read_json(summary_path)
        require({k:v for k,v in old.items() if k != 'completed_utc'} ==
                {k:v for k,v in summary.items() if k != 'completed_utc'}, 'Completed summary differs')
        return old
    write_json(summary_path, summary)
    return summary


def execute(reference, protocol_path, freeze_path, output):
    report, protocol, frames, splits, tasks = inspect_preflight(reference, protocol_path, freeze_path, output)
    require(report['training_ready'], 'Training gate blocked: ' + '; '.join(report['blockers']))
    training_libraries()  # Imports occur only after freeze/runtime/data gates.
    identity, fingerprint = report['identity'], report['run_fingerprint']
    output = output.resolve()
    require(output == (freeze_path.resolve().parent / 'runs' / fingerprint),
            'Training output must be <supplement-root>/runs/<run_fingerprint>; obtain the fingerprint through preflight first')
    if output.exists():
        require((output / 'run_manifest.json').is_file(), 'Existing output lacks an exact resumable manifest; choose a new run directory')
        manifest = read_json(output / 'run_manifest.json')
        require(manifest['run_fingerprint'] == fingerprint and manifest['identity'] == identity, 'Run identity changed; refuse resume')
    else:
        output.mkdir(parents=True)
        write_json(output / 'run_manifest.json', {'created_utc': now(), 'run_fingerprint': fingerprint, 'identity': identity,
                    'protocol_sha256': identity['protocol_sha256'], 'freeze_manifest_sha256': identity['supplement_freeze']['manifest_sha256'],
                    'task_ids': [task_id(t) for t in tasks], 'planned_tasks': 600, 'planned_fits': 7800,
                    'research_status': protocol['research_status'], 'reference_package_at_launch': str(reference.resolve())})
    lock = output / 'RUNNING.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        expected_ids = {task_id(t) for t in tasks}
        if (output / 'tasks').exists():
            require({p.name for p in (output / 'tasks').iterdir() if p.is_dir()}.issubset(expected_ids), 'Unexpected task checkpoint directory')
        # Validate every pre-existing checkpoint before performing even one new fit.
        # A late corrupted checkpoint must not be discovered only after earlier missing tasks run.
        for task in tasks:
            directory = output / 'tasks' / task_id(task)
            if directory.exists():
                split = next(s for s in splits[task['asset']] if s['period'] == task['period'] and s['fold'] == task['fold'])
                test = frames[task['asset']].iloc[split['test_origin_indices']]
                cached_metadata(directory, task, fingerprint,
                                identity['reference']['model_inputs'][task['asset']]['sha256'], test, protocol)
        new_fits = 0
        for number, task in enumerate(tasks, 1):
            split = next(s for s in splits[task['asset']] if s['period'] == task['period'] and s['fold'] == task['fold'])
            outcome = run_task(task, protocol, frames[task['asset']], split, output, fingerprint,
                               identity['reference']['model_inputs'][task['asset']]['sha256'])
            new_fits += outcome['new_fits']
            if number % 10 == 0:
                print(json.dumps({'completed_tasks': number, 'total_tasks': 600, 'new_fits_this_invocation': new_fits}), flush=True)
        final_report, _, _, _, _ = inspect_preflight(reference, protocol_path, freeze_path, output)
        require(final_report['training_ready'] and final_report['identity'] == identity, 'Source/input/runtime changed during execution')
        return collect(output, tasks, fingerprint, frames, splits, protocol, identity)
    finally:
        lock.unlink()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-package', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--freeze-manifest', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--report-output', type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--preflight-only', action='store_true')
    action.add_argument('--execute', action='store_true', help='Fit all frozen supplemental tasks; omitted means preflight only')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.execute:
            require(args.freeze_manifest is not None and args.output_dir is not None, '--execute requires --freeze-manifest and --output-dir')
            require(args.report_output is None, '--report-output is only for non-training preflight')
            print(json.dumps(execute(args.reference_package, args.protocol, args.freeze_manifest, args.output_dir)), flush=True)
        else:
            result, *_ = inspect_preflight(args.reference_package, args.protocol, args.freeze_manifest, args.output_dir)
            if args.report_output:
                target = args.report_output.resolve()
                require(not target.is_relative_to(args.reference_package.resolve()), 'Report may not modify reference package')
                write_json(target, result)
            print(json.dumps({'checks_passed': result['checks_passed'], 'training_ready': result['training_ready'],
                              'blockers': result['blockers'], 'new_model_fits_performed': 0,
                              'tasks': result['task_count'], 'planned_fits': result['planned_fit_count'],
                              'run_fingerprint': result['run_fingerprint']}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({'checks_passed': False, 'error': type(exc).__name__, 'message': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
