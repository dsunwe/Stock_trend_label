#!/usr/bin/env python3
"""Replay derived statistics from saved predictions and saved resample indices.

This distinct verification path never trains, fetches prices, regenerates labels,
draws new resamples, or relaxes the original engine's frozen-input checks. It does
not replace end-to-end validation against the omitted frozen source snapshot.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'research/cross_industry'
sys.path.insert(0,str(STUDY))
import summarize_experiment as original

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Hash mismatch: {path.name}')

def validate_ledgers(frame, context, sample, protocol):
    """Check internal pairing and planned dates, not labels against raw prices."""
    keys = list(original.PRED_KEYS)
    required = keys+['Fold','Actual','Probability','Prediction']
    if not set(required).issubset(frame) or frame[required].isna().any().any():
        raise ValueError('Incomplete model prediction ledger')
    if frame.duplicated(keys).any():
        raise ValueError('Duplicate model prediction rows')
    if set(frame.Asset) != set(sample['all_assets']) or set(frame.Period) != set(original.PERIODS):
        raise ValueError('Incomplete stock/period coverage')
    if not frame.Actual.isin([0,1]).all() or not frame.Prediction.isin([0,1]).all():
        raise ValueError('Nonbinary outcomes/predictions')
    score = frame.Probability.to_numpy(float)
    if not np.isfinite(score).all() or np.any((score<0)|(score>1)):
        raise ValueError('Invalid prediction scores')
    if not np.array_equal((score>=protocol['training']['threshold']).astype(int),frame.Prediction):
        raise ValueError('Inconsistent decision threshold')
    groups = frame.groupby(['Asset','Period',*original.CELL_KEYS],sort=False)
    if len(groups)!=len(sample['all_assets'])*2*len(original.CELLS):
        raise ValueError('Incomplete metric cells')
    expected = {}
    common = {}
    for asset in sample['all_assets']:
        for period in original.PERIODS:
            for label in original.LABELS:
                ref = groups.get_group((asset,period,'main','LR',label,'M0')).sort_values('Date')
                expected[(asset,period,label)] = ref[['Date','Fold','Actual']].reset_index(drop=True)
            dates = expected[(asset,period,'L1')][['Date','Fold']]
            if period in common and not dates.equals(common[period]):
                raise ValueError('Evaluation calendars differ between stocks')
            common[period] = dates
            plan = protocol['calendar_design']
            if period == 'development':
                specs=[(s['fold'],s['test_rows'],s['test_start'],s['test_end']) for s in plan['outer_folds']]
            else:
                specs=[(6,plan['retrospective_audit_expected_rows'],*plan['retrospective_audit_origins'])]
            if set(dates.Fold)!=set(s[0] for s in specs):
                raise ValueError('Unexpected fold identifiers')
            for fold,n,start,end in specs:
                d=dates.loc[dates.Fold.eq(fold),'Date']
                if len(d)!=n or d.iloc[0]!=start or d.iloc[-1]!=end or not d.is_monotonic_increasing:
                    raise ValueError('Recorded fold dates differ from the protocol')
            for rep,model,label,inp in original.CELLS:
                cell=groups.get_group((asset,period,rep,model,label,inp)).sort_values('Date')
                if not cell[['Date','Fold','Actual']].reset_index(drop=True).equals(expected[(asset,period,label)]):
                    raise ValueError('Dates, folds or outcomes disagree across paired cells')
                if any(g.Actual.nunique()!=2 for _,g in cell.groupby('Fold')):
                    raise ValueError('One-class evaluation fold')
                if rep=='main' and label=='L2' and inp=='M0':
                    if not cell.Probability.eq(.5).all() or not cell.Prediction.eq(1).all():
                        raise ValueError('L2 constant reference differs from the protocol')
    context_keys=['Asset','Period','Label','Model']
    required=context_keys+['Date','Fold','Actual','Probability','Prediction']
    if not set(required).issubset(context) or context[required].isna().any().any():
        raise ValueError('Incomplete contextual ledger')
    if context.duplicated(context_keys+['Date']).any():
        raise ValueError('Duplicate contextual predictions')
    cgroups=context.groupby(context_keys,sort=False)
    target={(a,p,l,m) for a in sample['all_assets'] for p in original.PERIODS
            for l,m in [('L1','KnownComponentRule'),('L1','TrainingMajority'),('L2','TrainingMajority')]}
    if set(cgroups.groups)!=target:
        raise ValueError('Incomplete contextual cells')
    for (asset,period,label,model),cell in cgroups:
        if not cell.sort_values('Date')[['Date','Fold','Actual']].reset_index(drop=True).equals(expected[(asset,period,label)]):
            raise ValueError('Contextual dates/outcomes disagree with model ledgers')
        if not cell.Prediction.isin([0,1]).all() or not np.array_equal(cell.Prediction,cell.Probability):
            raise ValueError('Contextual outputs must be deterministic binary scores')
    return frame.sort_values(keys).reset_index(drop=True)

def compare_frame(actual, expected_path, keys):
    expected=pd.read_csv(expected_path,float_precision='round_trip')
    a=actual.sort_values(keys).reset_index(drop=True)
    b=expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[b.columns],b,check_dtype=False,check_exact=False,
                                  atol=1e-12,rtol=1e-12)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--points-only',action='store_true',help='Skip replay of the six saved bootstrap index sets')
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    saved=ROOT/'saved_statistics'; run=ROOT/'saved_run'
    meta=json.loads((saved/'metadata.json').read_text())
    summary=json.loads((run/'run_summary.json').read_text())
    protocol=json.loads((STUDY/'protocol.json').read_text())
    sample=json.loads((STUDY/'sample_manifest.json').read_text())
    check_hash(STUDY/'summarize_experiment.py',meta['statistics_code_sha256'])
    check_hash(STUDY/'protocol.json',meta['protocol_sha256'])
    check_hash(STUDY/'sample_manifest.json',meta['sample_sha256'])
    for filename,field in [('all_predictions.csv','all_predictions_sha256'),('context_predictions.csv','context_predictions_sha256')]:
        check_hash(run/filename,summary[field])
    for filename,rec in meta['output_files'].items():
        check_hash(saved/filename,rec['sha256'])
    frame=pd.read_csv(run/'all_predictions.csv',float_precision='round_trip')
    context=pd.read_csv(run/'context_predictions.csv',float_precision='round_trip')
    if len(frame)!=summary['prediction_rows'] or len(context)!=summary['context_rows']:
        raise ValueError('Ledger row count differs from the training record')
    frame=validate_ledgers(frame,context,sample,protocol)
    args.output.mkdir(parents=True,exist_ok=True)
    scores=original.asset_point_scores(frame)
    aggregates=original.aggregate_point_scores(scores,sample)
    context_rows=[]
    for key,cell in context.groupby(['Asset','Period','Label','Model'],sort=False):
        cell=cell.sort_values('Date')
        context_rows.append({**dict(zip(['Asset','Period','Label','Model'],key)),
                             'Rows':len(cell),'StartDate':cell.Date.iloc[0],'EndDate':cell.Date.iloc[-1],
                             **original.point_metrics(cell.Actual.to_numpy(),cell.Prediction.to_numpy(),cell.Probability.to_numpy())})
    contexts=pd.DataFrame(context_rows)
    for filename,value,keys in [
        ('asset_scores.csv',scores,['Asset','Period',*original.CELL_KEYS]),
        ('aggregate_scores.csv',aggregates,['ReportingSet','Period',*original.CELL_KEYS]),
        ('context_scores.csv',contexts,['Asset','Period','Label','Model'])]:
        compare_frame(value,saved/filename,keys)
        value.to_csv(args.output/filename,index=False)
    replay_records=[]
    if not args.points_only:
        aggregate_rows,asset_rows=[],[]
        for period in original.PERIODS:
            dates,folds,joint,y,p0,p1=original.period_arrays(frame,sample,period)
            point=original.paired_ba_increment(y,p0,p1,np.ones((1,len(dates)))).reshape(25,len(original.INCREMENTS))
            point=original.with_label_contrasts(point)
            for rec in [x for x in meta['bootstrap_metadata'] if x['period']==period]:
                block=rec['block_length']
                with np.load(saved/rec['indices_file'],allow_pickle=False) as f:
                    indices=f['indices']
                    if not np.array_equal(f['dates'],dates.astype(str)) or not np.array_equal(f['folds'],folds):
                        raise ValueError('Saved resampling calendar differs from predictions')
                    if not np.array_equal(f['assets'],sample['all_assets']) or not np.array_equal(f['labels'],original.LABELS):
                        raise ValueError('Saved resampling ordering differs')
                weights=original.indices_to_weights(indices,len(dates))
                with threadpool_limits(limits=1):
                    draw=original.paired_ba_increment(y,p0,p1,weights).reshape(len(indices),25,len(original.INCREMENTS))
                draw=original.with_label_contrasts(draw)
                with np.load(saved/rec['effects_file'],allow_pickle=False) as f:
                    np.testing.assert_allclose(draw,f['effects'],atol=1e-12,rtol=1e-12)
                    np.testing.assert_allclose(point,f['points'],atol=1e-12,rtol=1e-12)
                for a,asset in enumerate(sample['all_assets']):
                    for e,effect_key in enumerate(original.EFFECTS):
                        asset_rows.append({'Asset':asset,'Period':period,'StockCount':1,
                            **dict(zip(original.EFFECT_KEYS,effect_key)),'BlockLength':block,
                            **original.inference(point[a,e],draw[:,a,e],include_p=False),
                            'HolmP':np.nan,'HolmFamilySize':0,'SignificantHolm05':False,
                            'InferenceRole':'descriptive heterogeneity'})
                for group,assets in original.reporting_sets(sample).items():
                    positions=[sample['all_assets'].index(a) for a in assets]
                    gp=point[positions].mean(axis=0);gd=draw[:,positions].mean(axis=1)
                    for e,effect_key in enumerate(original.EFFECTS):
                        aggregate_rows.append({'ReportingSet':group,'Period':period,'StockCount':len(positions),
                            **dict(zip(original.EFFECT_KEYS,effect_key)),'BlockLength':block,
                            **original.inference(gp[e],gd[:,e],include_p=group=='additional22')})
                replay_records.append({'period':period,'block':block,'saved_draws_replayed':len(indices)})
        aggregate_effects=original.apply_holm(pd.DataFrame(aggregate_rows))
        asset_effects=pd.DataFrame(asset_rows)
        for filename,value,keys in [
            ('aggregate_effects.csv',aggregate_effects,['ReportingSet','Period',*original.EFFECT_KEYS,'BlockLength']),
            ('asset_effects.csv',asset_effects,['Asset','Period',*original.EFFECT_KEYS,'BlockLength'])]:
            compare_frame(value,saved/filename,keys)
            value.to_csv(args.output/filename,index=False)
    result={'passed':True,'mode':'points_only' if args.points_only else 'saved_index_statistical_replay',
            'model_prediction_rows':len(frame),'context_prediction_rows':len(context),
            'metric_cells':len(scores),'bootstrap_records':replay_records,
            'numeric_comparison_tolerance':{'absolute':1e-12,'relative':1e-12},
            'scope':'Predictions, pairing and saved statistical resamples; not original label/feature reconstruction, model refitting or source-price verification.'}
    (args.output/'replay_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
