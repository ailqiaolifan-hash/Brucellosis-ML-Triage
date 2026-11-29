"""Exploratory selection on the already-used 450-record validation set.

This is deliberately separate from the development-CV-selected primary model.
It evaluates ONLY the 100 configurations already frozen in wide_trials.json.
The reported selected-sample AUC is NOT independent validation performance.
Bootstrap intervals condition on the selected configuration and do not correct
the optimism introduced by selecting it on these same 450 records.

Run only after the primary saved model, predictions and metrics are complete:
    python formal/code/exploratory_validation_selection.py --workers 2

This module does not execute training on import. It never writes primary files.
"""
import os
for _thread_name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread_name]='1'

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import hashlib
import importlib.metadata
import json
import math
import platform
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'benchmark'))
from search_models import fit,prob
from core import bootstrap_rows,youden
import round2_stageB as bench
from evaluate import bootstrap,NBOOT,BSEED

ROLE='exploratory_validation_set_selected_not_independent_validation'
BIAS='selection_on_same_450_records; apparent_selection_set_performance; conditional_CI_not_selection_bias_corrected'
PRIMARY_REFERENCE_BIAS='development-CV-selected; historically_examined_internal_validation_reference'
_X=_Y=_Z=_VY=_ALGORITHM=_SEED=None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(value):
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if isinstance(value,np.generic):return jsonable(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as handle:
        json.dump(jsonable(value),handle,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        handle.write('\n');handle.flush();os.fsync(handle.fileno())
    tmp.replace(path)


def atomic_csv(path,frame):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    frame.to_csv(tmp,index=False,float_format='%.17g')
    tmp.replace(path)


def atomic_joblib(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    joblib.dump(value,tmp)
    tmp.replace(path)


def load_json(path):return json.loads(Path(path).read_text())


def checked_probabilities(p,n):
    p=np.asarray(p,dtype=float)
    assert p.shape==(n,) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p


def auc_pair_credit(y,p):
    """Integer twice-concordance avoids floating point artefacts in AUC ties."""
    y=np.asarray(y,dtype=int);n1=int((y==1).sum());n0=int((y==0).sum())
    assert n1>0 and n0>0
    twice=2*rankdata(p,method='average')[y==1].sum()-n1*(n1+1)
    assert float(twice).is_integer()
    twice=int(twice);auc=twice/(2*n1*n0)
    assert abs(auc-roc_auc_score(y,p))<1e-14
    return twice,auc


def worker_init(x,y,z,validation_y,algorithm,seed):
    global _X,_Y,_Z,_VY,_ALGORITHM,_SEED
    _X=x;_Y=y;_Z=z;_VY=validation_y;_ALGORITHM=algorithm;_SEED=seed


def fit_frozen_trial(row):
    model,warnings=fit(_ALGORITHM,row['params'],_X,_Y,_SEED)
    p=checked_probabilities(prob(model,_Z),len(_Z))
    twice,auc=auc_pair_credit(_VY,p)
    return {'trial':int(row['trial']),'selection_set_roc_auc':auc,
            'selection_auc_pair_credit_twice':twice,
            'selection_set_average_precision':float(average_precision_score(_VY,p)),
            'convergence_warning_count':len(warnings),'convergence_warnings':warnings},p


def metric_rows(label,split,estimates,trial,threshold,role):
    primary_reference=role=='primary_CV_selected_reference_in_exploratory_comparison'
    return {'model':label,'split':split,'trial':int(trial),'threshold':float(threshold),
            'analysis_role':role,'selection_bias_status':PRIMARY_REFERENCE_BIAS if primary_reference else BIAS,
            'interval_interpretation':'conditional_on_fixed_model_configuration; not selection-bias-corrected',
            **estimates}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--primary-model',type=Path,default=ROOT/'analysis/final/locked_model.joblib')
    args=parser.parse_args()
    assert 1<=args.workers<=8,'Use 1..8 workers; each estimator is already single-threaded.'
    assert NBOOT==1000,'The requested conditional bootstrap budget is 1000.'
    selection=ROOT/'analysis/selection/full';primary_dir=ROOT/'analysis/final'
    out=ROOT/'analysis/exploratory_validation_selected'
    primary_model=args.primary_model.resolve()
    assert primary_model.parent==primary_dir.resolve(),'The source model must be in the immutable primary result directory.'
    source_paths=[
        primary_model,primary_dir/'locked_primary.json',primary_dir/'primary_metrics.csv',
        primary_dir/'row_level_predictions.csv',selection/'locked_primary.json',
        selection/'wide_trials.json',selection/'tune_protocol.json',selection/'development_oof.csv',
        ROOT/'input/cohort_observed.csv',ROOT/'input/frozen_split.csv',ROOT/'input/frozen_outer_folds.csv',
        ROOT/'benchmark/search_protocol.json',ROOT/'benchmark/original_config.yaml',
        ROOT/'benchmark/frozen_split.csv',ROOT/'benchmark/frozen_outer_folds.csv',
        ROOT/'benchmark/source_inner_fold_assignments.csv',
        Path(__file__).resolve(),ROOT/'code/evaluate.py',ROOT/'code/selection.py',
        ROOT/'benchmark/search_models.py',ROOT/'benchmark/core.py',ROOT/'benchmark/round2_stageB.py',
    ]
    native_primary=primary_dir/'xgboost_model.json'
    if native_primary.is_file():source_paths.append(native_primary)
    for path in source_paths:
        if not path.is_file():raise FileNotFoundError(f'Primary model/metrics or frozen source is not ready: {path}')
    lock=load_json(selection/'locked_primary.json')
    assert load_json(primary_dir/'locked_primary.json')==lock
    trials=load_json(selection/'wide_trials.json')
    protocol=load_json(selection/'tune_protocol.json')
    assert lock['trials']==protocol['n_candidates']==100 and len(trials)==100
    trials=sorted(trials,key=lambda r:int(r['trial']))
    assert [r['trial'] for r in trials]==list(range(100))
    assert lock['algorithm']==protocol['algorithm']=='XGBoost','This frozen stage is the XGBoost 100-configuration experiment.'
    assert lock['single_model_only'] is True and protocol['one_model_only'] is True
    features=lock['features'];seed=int(lock['model_seed'])
    assert features==protocol['features'] and len(features)==lock['n_features']
    cv_best=max(trials,key=lambda r:(r['mean_cv_auc'],-int(r['trial'])))
    assert cv_best['trial']==lock['best_trial'] and cv_best['params']==lock['params']
    for row in trials:
        assert len(row['fold_auc'])==15 and abs(np.mean(row['fold_auc'])-row['mean_cv_auc'])<1e-12
        name=row['predictions_file'];assert Path(name).name==name
        path=selection/name
        if not path.is_file():raise FileNotFoundError(path)
        source_paths.append(path)
    before={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
    versions={'python':platform.python_version()}
    for package in ['numpy','pandas','scipy','scikit-learn','xgboost','joblib']:
        versions[package]=importlib.metadata.version(package)
    guard={'source_sha256':before,'versions':versions,'algorithm':lock['algorithm'],'features':features,
           'model_seed':seed,'candidate_count':100,'selection_rule':'highest 450-record AUC; ties higher mean_15fold_CV_AUC then lower trial number',
           'auc_ties':'exact integer twice-concordance, equivalent to rank ROC-AUC',
           'no_new_search':True,'no_feature_choices':True,'analysis_role':ROLE,'selection_bias_status':BIAS,
           'bootstrap_replicates':NBOOT,'bootstrap_seed':BSEED}
    guard_digest=hashlib.sha256(json.dumps(guard,sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    # A lock guards atomic resume bookkeeping against two simultaneous launches.
    with (out/'.run.lock').open('w') as lock_handle:
        fcntl.flock(lock_handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gp=out/'source_version_guard.json'
        if gp.exists():assert load_json(gp)==guard,'Source or implementation changed; do not combine incompatible checkpoints.'
        else:
            assert not (out/'checkpoints').exists(),'Orphan checkpoints lack a source/version guard.'
            atomic_json(gp,guard)
        checkpoints=out/'checkpoints';checkpoints.mkdir(exist_ok=True)
        status='running'
        try:
            D,V,_=bench.load(ROOT/'input/cohort_observed.csv')
            assert len(D)==1072 and len(V)==450
            frozen=joblib.load(primary_model)
            assert frozen['features']==features and frozen['params']==lock['params']
            assert frozen.get('algorithm',lock['algorithm'])==lock['algorithm']
            assert int(frozen.get('model_seed',seed))==seed
            assert abs(float(frozen['threshold'])-float(lock['threshold']))<1e-15
            prep=frozen['preprocessor'];prep_hash=joblib.hash(prep)
            assert prep.scope=='all' and prep.imputer._fit_X.shape[0]==len(D)
            expected_donors=prep.scaler.transform(D[prep.labs].astype(float))
            assert np.array_equal(prep.imputer._fit_X,expected_donors,equal_nan=True),'Preprocessor donors differ from the frozen full development rows.'
            X=prep.transform(D)[features];Z=prep.transform(V)[features]
            assert joblib.hash(prep)==prep_hash,'Transform mutated the immutable preprocessor.'
            primary_predictions=pd.read_csv(primary_dir/'row_level_predictions.csv',float_precision='round_trip')
            pp=primary_predictions.query('split=="validation"').reset_index(drop=True)
            pdv=primary_predictions.query('split=="development_oof"').reset_index(drop=True)
            assert pp.patient_id.tolist()==V.patient_id.tolist() and pdv.patient_id.tolist()==D.patient_id.tolist()
            assert np.array_equal(pp.y.to_numpy(),V.y.to_numpy())
            primary_p=checked_probabilities(prob(frozen['model'],Z),len(V))
            assert np.array_equal(primary_p,pp.probability.to_numpy()),'Saved primary model does not reproduce its frozen 450 predictions.'
            primary_metrics=pd.read_csv(primary_dir/'primary_metrics.csv',float_precision='round_trip')
            primary_val=primary_metrics.query('split=="validation"').iloc[0]
            assert abs(roc_auc_score(V.y,primary_p)-primary_val.roc_auc)<1e-12
            rows={};predictions={}
            for row in trials:
                i=int(row['trial']);rp=checkpoints/f'trial_{i:03d}.json';cp=checkpoints/f'trial_{i:03d}_predictions.csv'
                if not rp.exists():continue
                cached=load_json(rp)
                assert cached['guard_sha256']==guard_digest and cached['params']==row['params']
                assert cached['trial']==i and cached['mean_15fold_cv_auc']==row['mean_cv_auc']
                assert cp.is_file() and sha(cp)==cached['prediction_sha256']
                zz=pd.read_csv(cp,float_precision='round_trip')
                assert zz.patient_id.tolist()==V.patient_id.tolist() and np.array_equal(zz.y,V.y)
                p=checked_probabilities(zz.probability,len(V));twice,auc=auc_pair_credit(V.y,p)
                assert twice==cached['selection_auc_pair_credit_twice'] and abs(auc-cached['selection_set_roc_auc'])<1e-15
                assert abs(average_precision_score(V.y,p)-cached['selection_set_average_precision'])<1e-14
                rows[i]=cached;predictions[i]=p

            def save_result(row,result,p):
                i=int(row['trial']);cp=checkpoints/f'trial_{i:03d}_predictions.csv'
                frame=V[['patient_id','patient_key','group','y']].copy()
                frame['trial']=i;frame['probability']=p;frame['analysis_role']=ROLE
                atomic_csv(cp,frame)
                result.update({'candidate':row['candidate'],'params':row['params'],
                    'mean_15fold_cv_auc':float(row['mean_cv_auc']),
                    'development_average_oof_auc':float(row['average_oof_auc']),
                    'n_features':len(features),'development_n':len(D),'selection_set_n':len(V),
                    'model_seed':seed,'guard_sha256':guard_digest,'prediction_sha256':sha(cp),
                    'analysis_role':ROLE,'selection_bias_status':BIAS})
                atomic_json(checkpoints/f'trial_{i:03d}.json',result)
                rows[i]=result;predictions[i]=p
                atomic_json(out/'progress.json',{'status':'running','completed':len(rows),'required':100,'analysis_role':ROLE,'source_guard_sha256':guard_digest})
                print('EXPLORATORY_FIXED100',len(rows),'/100','trial',i,'selection-set AUC',result['selection_set_roc_auc'],flush=True)

            pending=[r for r in trials if r['trial'] not in rows]
            if pending and args.workers==1:
                worker_init(X,D.y.to_numpy(),Z,V.y.to_numpy(),lock['algorithm'],seed)
                for row in pending:
                    result,p=fit_frozen_trial(row);save_result(row,result,p)
            elif pending:
                with ProcessPoolExecutor(max_workers=args.workers,initializer=worker_init,
                        initargs=(X,D.y.to_numpy(),Z,V.y.to_numpy(),lock['algorithm'],seed)) as pool:
                    futures={pool.submit(fit_frozen_trial,row):row for row in pending}
                    for future in as_completed(futures):
                        row=futures[future]
                        try:result,p=future.result()
                        except Exception as error:
                            atomic_json(checkpoints/f'failed_trial_{row["trial"]:03d}.json',{'trial':row['trial'],'error':str(error),'guard_sha256':guard_digest})
                            raise
                        save_result(row,result,p)
            assert set(rows)==set(range(100)) and set(predictions)==set(range(100))
            # Selection is intentionally on the 450-record set, not on CV.
            chosen=max(rows.values(),key=lambda r:(r['selection_auc_pair_credit_twice'],r['mean_15fold_cv_auc'],-r['trial']))
            chosen_trial=int(chosen['trial']);source_trial=trials[chosen_trial]
            assert np.array_equal(predictions[lock['best_trial']],primary_p),'Same-seed primary candidate replay differs.'
            assert chosen['selection_set_roc_auc']+1e-14>=float(primary_val.roc_auc)
            ledger=[]
            for i in range(100):
                r=rows[i].copy();r['params_json']=json.dumps(r.pop('params'),sort_keys=True)
                r['convergence_warnings']=json.dumps(r['convergence_warnings'],ensure_ascii=False)
                r['selected_by_450_auc']=i==chosen_trial;r['primary_selected_by_cv']=i==lock['best_trial']
                ledger.append(r)
            atomic_csv(out/'all_100_trial_comparison.csv',pd.DataFrame(ledger))
            all_predictions=pd.concat([pd.read_csv(checkpoints/f'trial_{i:03d}_predictions.csv',float_precision='round_trip') for i in range(100)],ignore_index=True)
            assert len(all_predictions)==45000
            atomic_csv(out/'all_100_selection_set_predictions.csv',all_predictions)
            with np.load(selection/source_trial['predictions_file']) as npz:
                q=checked_probabilities(npz['mean_oof'],len(D));repeats=np.asarray(npz['oof'])
                assert repeats.shape==(3,len(D)) and np.array_equal(repeats.mean(0),q)
            assert abs(roc_auc_score(D.y,q)-source_trial['average_oof_auc'])<1e-12
            threshold=float(youden(D.y,q))
            selected_model,selected_warnings=fit(lock['algorithm'],source_trial['params'],X,D.y,seed)
            selected_p=checked_probabilities(prob(selected_model,Z),len(V))
            assert np.array_equal(selected_p,predictions[chosen_trial]),'Chosen single-model replay changed predictions.'
            assert joblib.hash(prep)==prep_hash
            selected_lock={'algorithm':lock['algorithm'],'features':features,'params':source_trial['params'],
                'n_features':len(features),'model_seed':seed,'trial':chosen_trial,'threshold':threshold,
                'threshold_source':'chosen existing trial development repeated-CV averaged OOF Youden',
                'mean_15fold_cv_auc':source_trial['mean_cv_auc'],'development_average_oof_auc':source_trial['average_oof_auc'],
                'selection_set_roc_auc':chosen['selection_set_roc_auc'],'selection_set_average_precision':chosen['selection_set_average_precision'],
                'selection_rule':guard['selection_rule'],'source_trial_count':100,'no_additional_search':True,
                'single_model_only':True,'analysis_role':ROLE,'selection_bias_status':BIAS,
                'independent_validation':False,'primary_cv_selected_trial':lock['best_trial'],
                'source_guard_sha256':guard_digest,'preprocessor_state_hash':prep_hash,
                'convergence_warnings':selected_warnings}
            atomic_json(out/'selected_parameters_and_threshold.json',selected_lock)
            atomic_joblib(out/'selected_single_model.joblib',{'model':selected_model,'preprocessor':prep,**selected_lock})
            native_tmp=out/'selected_xgboost_model.tmp.json';selected_model.save_model(native_tmp)
            native_tmp.replace(out/'selected_xgboost_model.json')
            selected_rows=pd.concat([
                D[['patient_id','patient_key','group','y','age_num','sex_male']].assign(split='development_oof',probability=q),
                V[['patient_id','patient_key','group','y','age_num','sex_male']].assign(split='selection_set_450',probability=selected_p)
            ],ignore_index=True)
            selected_rows['trial']=chosen_trial;selected_rows['threshold']=threshold
            selected_rows['prediction']=selected_rows.probability>=threshold
            selected_rows['analysis_role']=ROLE;selected_rows['selection_bias_status']=BIAS
            atomic_csv(out/'selected_row_level_predictions.csv',selected_rows)
            md,bd=bootstrap(D,q,threshold,out,'selected_development_oof')
            mv,bv=bootstrap(V,selected_p,threshold,out,'selected_selection_set_450')
            assert len(bd)==len(bv)==1000
            metric_table=[metric_rows('validation_selected_exploratory','development_oof',md,chosen_trial,threshold,ROLE),
                          metric_rows('validation_selected_exploratory','selection_set_450',mv,chosen_trial,threshold,ROLE)]
            for _,r in primary_metrics.iterrows():
                estimates=r.drop(labels=['split','threshold']).to_dict()
                metric_table.append(metric_rows('cv_selected_primary_reference',
                    'same_450_selection_set' if r['split']=='validation' else 'development_oof',
                    estimates,lock['best_trial'],r['threshold'],'primary_CV_selected_reference_in_exploratory_comparison'))
            atomic_csv(out/'conditional_metrics_comparison.csv',pd.DataFrame(metric_table))
            # The same resampled rows are used for both fixed-model score vectors.
            paired=[];vy=V.y.to_numpy()
            for replicate,ix in enumerate(bootstrap_rows(vy,1000,BSEED,V.patient_key),1):
                yy=vy[ix]
                if len(np.unique(yy))<2:
                    paired.append({'replicate':replicate,'selected_auc':np.nan,'primary_auc':np.nan,'auc_difference':np.nan,
                                   'selected_ap':np.nan,'primary_ap':np.nan,'ap_difference':np.nan})
                    continue
                sa=float(roc_auc_score(yy,selected_p[ix]));pa=float(roc_auc_score(yy,primary_p[ix]))
                sp=float(average_precision_score(yy,selected_p[ix]));pp0=float(average_precision_score(yy,primary_p[ix]))
                paired.append({'replicate':replicate,'selected_auc':sa,'primary_auc':pa,'auc_difference':sa-pa,
                               'selected_ap':sp,'primary_ap':pp0,'ap_difference':sp-pp0})
            paired=pd.DataFrame(paired);assert len(paired)==1000
            assert np.allclose(paired.selected_auc,bv.roc_auc,equal_nan=True,atol=1e-14,rtol=0)
            atomic_csv(out/'paired_bootstrap_selected_minus_primary.csv',paired)
            comparisons=[]
            for metric,values,point in [
                    ('roc_auc',paired.auc_difference,roc_auc_score(vy,selected_p)-roc_auc_score(vy,primary_p)),
                    ('average_precision',paired.ap_difference,average_precision_score(vy,selected_p)-average_precision_score(vy,primary_p))]:
                clean=values.dropna();lo,hi=clean.quantile([.025,.975]).tolist()
                comparisons.append({'metric':metric,'difference_selected_minus_primary':point,'ci_lower':lo,'ci_upper':hi,
                    'valid_bootstrap':len(clean),'requested_bootstrap':1000,'analysis_role':ROLE,'selection_bias_status':BIAS,
                    'interval_interpretation':'paired conditional bootstrap; candidate selection was NOT repeated; not a selection-adjusted test of superiority'})
            atomic_csv(out/'paired_comparison_conditional_intervals.csv',pd.DataFrame(comparisons))
            text=(
                '# 探索性：在既定 450 条记录上选择 AUC 最高的已有配置\n\n'
                '本目录与开发集交叉验证选出的论文主模型分开保存。仅重新拟合已经冻结的 100 个配置，不增加搜索、不重新选特征、不改变训练/验证划分。所有拟合仅使用开发集，预处理器来自原主模型，未重新拟合。\n\n'
                f'选中 trial {chosen_trial}；450 条选择集 AUC = {mv["roc_auc"]:.9f}。开发集 CV 主模型为 trial {lock["best_trial"]}；其在同一 450 条记录上的 AUC = {float(primary_val.roc_auc):.9f}。\n\n'
                '由于选取依据就是这 450 条记录上的 AUC，选中模型的该 AUC 应称为选择集表现，不能称为独立、无偏或外部验证性能。1000 次 Bootstrap 将所选模型固定，仅反映条件于该模型的抽样波动，未重做候选筛选，因此没有校正选择乐观偏倚，也不能用于证明筛选后模型具有经选择校正的优势。\n\n'
                '分类阈值仍取所选配置原有开发集重复交叉验证 OOF 预测的 Youden 阈值，未在 450 条记录上选择阈值。最终保存的是单个模型；重复 CV 的平均预测仅用于开发集诊断与阈值。Bootstrap 沿用冻结关联键进行簇抽样，关联键不等于已核实的独立患者身份。\n\n'
                'all_100_trial_comparison.csv 保留全部候选的 CV 与选择集结果；all_100_selection_set_predictions.csv 保留所有 45,000 条预测；selected_parameters_and_threshold.json、selected_single_model.joblib 与 selected_xgboost_model.json 保存确切配置及模型。primary_immutability_audit.json 记录主模型文件前后哈希。\n'
            )
            (out/'README_CN.md').write_text(text)
            assert joblib.hash(prep)==prep_hash
            status='complete'
            atomic_json(out/'progress.json',{'status':status,'completed':100,'required':100,'selected_trial':chosen_trial,
                'primary_cv_selected_trial':lock['best_trial'],'selection_set_auc':mv['roc_auc'],
                'analysis_role':ROLE,'selection_bias_status':BIAS,'source_guard_sha256':guard_digest})
            print('EXPLORATORY_COMPLETE','trial',chosen_trial,'selection-set AUC',mv['roc_auc'],flush=True)
        finally:
            after={str(p.relative_to(ROOT)):sha(p) if p.is_file() else None for p in source_paths}
            unchanged=after==before
            atomic_json(out/'primary_immutability_audit.json',{'status':'PASS' if unchanged else 'FAIL',
                'operation_status':status,'all_protected_source_files_unchanged':unchanged,
                'sha256_before':before,'sha256_after':after,'analysis_role':ROLE})
            assert unchanged,'A protected primary/frozen input changed during exploration; stop and investigate.'


if __name__=='__main__':
    main()
