"""Independently verify completed saved predictions, metrics and 1,000 bootstraps.

No fitting, training, parameter search, or mutation of the analysis outputs.
This module intentionally does not import the model pipeline or metric helpers.
"""
from pathlib import Path
import argparse, hashlib, json, math
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score

METRICS = ['roc_auc','pr_auc','accuracy','sensitivity','specificity','ppv','npv','f1','balanced_accuracy','brier']
COUNTS = ['n','cases','controls','tn','fp','fn','tp']

def independent_metrics(y, p, threshold):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float); pred=p>=threshold
    tp=int(np.count_nonzero((y==1)&pred)); fn=int(np.count_nonzero((y==1)&~pred))
    fp=int(np.count_nonzero((y==0)&pred)); tn=int(np.count_nonzero((y==0)&~pred))
    div=lambda a,b: float(a/b) if b else np.nan
    se=div(tp,tp+fn); sp=div(tn,tn+fp); two=len(np.unique(y))==2
    return dict(n=len(y),cases=tp+fn,controls=tn+fp,tn=tn,fp=fp,fn=fn,tp=tp,
        roc_auc=float(roc_auc_score(y,p)) if two else np.nan,
        pr_auc=float(average_precision_score(y,p)) if two else np.nan,
        accuracy=div(tp+tn,len(y)),sensitivity=se,specificity=sp,ppv=div(tp,tp+fp),
        npv=div(tn,tn+fn),f1=div(2*tp,2*tp+fp+fn),balanced_accuracy=(se+sp)/2,
        brier=float(np.mean((y-p)**2)) if len(y) else np.nan)

def cluster_draws(keys, n=1000, seed=2029):
    """Freeze lexicographic key order; sample keys and retain every member row."""
    keys=np.asarray(keys); levels=np.unique(keys)
    rows=[np.where(keys==level)[0] for level in levels]
    rng=np.random.default_rng(seed)
    for _ in range(n):
        take=rng.integers(0,len(levels),size=len(levels))
        yield np.concatenate([rows[int(j)] for j in take])

def count_youden(y,p):
    y=np.asarray(y);p=np.asarray(p);candidates=np.unique(p[np.isfinite(p)])
    j=[]
    for t in candidates:
        pred=p>=t
        j.append(pred[y==1].mean()-pred[y==0].mean())
    j=np.array(j);best=j.max()
    return float(candidates[np.isclose(j,best,atol=1e-12,rtol=0)].min()),float(best)

def simple_calibration(y,p):
    # XGBoost saved validation scores originate in float32. Preserve that
    # reduction precision; the development average-repeat scores are float64.
    # This is an independent computation, not an import of the pipeline helper.
    y=np.asarray(y,dtype=float);p=np.asarray(p)
    edges=np.unique(np.quantile(p,np.linspace(0,1,11)))
    bins=np.searchsorted(edges[1:-1],p,side='left') if len(edges)>1 else np.zeros(len(p),int)
    ece=sum(np.count_nonzero(bins==i)*abs(y[bins==i].mean()-p[bins==i].mean()) for i in np.unique(bins))/len(p)
    return {'brier':float(np.mean((y-p)**2)),'ece':float(ece),
      'observed_event_rate':float(y.mean()),'mean_predicted_risk':float(p.mean()),
      'observed_expected_ratio':float(y.sum()/p.sum()) if p.sum() else np.nan}

def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,(np.integer,np.floating)):v=v.item()
    if isinstance(v,float) and not np.isfinite(v):return None
    return v

def run(project, final_dir=None, strict=True):
    project=Path(project); final=Path(final_dir) if final_dir else project/'formal/analysis/final'
    output=project/'qa/final_metrics_independent';output.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(project/'formal/input/cohort_observed.csv',float_precision='round_trip')
    pred=pd.read_csv(final/'row_level_predictions.csv',float_precision='round_trip')
    saved=pd.read_csv(final/'primary_metrics.csv',float_precision='round_trip')
    lock=json.loads((final/'locked_primary.json').read_text())
    checks=[]; summaries=[]
    def check(name,ok,details=''):
        checks.append(dict(check=name,pass_check=bool(ok),details=str(details)))
    def eq(name,a,b,tol=2e-12):
        a=float(a);b=float(b)
        ok=(np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a-b)<=tol)
        check(name,ok,dict(recomputed=clean(a),saved=clean(b),tolerance=tol))
    selection=project/'formal/analysis/selection/full'
    path=json.loads((selection/'greedy_path.json').read_text())
    check('greedy_all51_counts',len(path)==51 and [r['k'] for r in path]==list(range(1,52)))
    for r in path:
        eq(f'greedy_k{r["k"]}_mean',np.mean(r['fold_auc']),r['mean_auc'])
        eq(f'greedy_k{r["k"]}_SD',np.std(r['fold_auc'],ddof=1),r['sd_auc'])
        eq(f'greedy_k{r["k"]}_SE',np.std(r['fold_auc'],ddof=1)/np.sqrt(5),r['se_auc'])
    peak=max(path,key=lambda r:r['mean_auc']);cutoff=peak['mean_auc']-peak['se_auc']
    chosen=next(r for r in path if r['mean_auc']>=cutoff-1e-12)
    check('standard_oneSE_minimum_k',chosen['k']==lock['n_features'],dict(chosen=chosen['k'],locked=lock['n_features']))
    check('standard_oneSE_membership',chosen['features']==lock['features'])
    eq('standard_oneSE_cutoff',cutoff,lock['one_se_cutoff'])
    trials=json.loads((selection/'wide_trials.json').read_text())
    check('primary_search_exact100',len(trials)==100 and [r['trial'] for r in trials]==list(range(100)))
    for r in trials:eq(f'trial{r["trial"]}_objective15fold',np.mean(r['fold_auc']),r['mean_cv_auc'])
    best=max(trials,key=lambda r:r['mean_cv_auc'])
    check('primary_selected_by_developmentCV',best['trial']==lock['best_trial'])
    check('primary_parameters_match_selected_trial',best['params']==lock['params'])
    eq('primary_CV_objective',best['mean_cv_auc'],lock['mean_15fold_auc'])
    check('raw_1522',len(raw)==1522,len(raw)); check('pred_1522_unique_ids',len(pred)==1522 and pred.patient_id.is_unique,len(pred))
    check('same_record_id_set',set(pred.patient_id)==set(raw.patient_id))
    rawindex=raw.set_index('patient_id');aligned=rawindex.loc[pred.patient_id]
    for key in ['y','group','patient_key']:
        check('row_alignment_'+key,np.array_equal(aligned[key].to_numpy(),pred[key].to_numpy()))
    check('outcome_positive_is_B',np.array_equal(pred.y.to_numpy(),(pred.group=='B').astype(int).to_numpy()))
    check('probabilities_finite_in_unit_interval',np.isfinite(pred.probability).all() and pred.probability.between(0,1).all())
    check('threshold_exactly_locked',(pred.threshold==lock['threshold']).all())
    check('record_prediction_consistent',np.array_equal(pred.prediction.astype(int),(pred.probability>=lock['threshold']).astype(int)))
    for split,expected in [('development_oof',1072),('validation',450)]:
        q=pred[pred.split==split].copy();check(split+'_n',len(q)==expected,len(q))
        source_split='development' if split=='development_oof' else split
        check(split+'_source_assignment',(rawindex.loc[q.patient_id,'split']==source_split).all())
        if split=='development_oof':
            th,j=count_youden(q.y,q.probability);eq('development_youden_lowest_finite_tie',th,lock['threshold'])
        s=saved[saved.split==split].iloc[0]
        rec=independent_metrics(q.y,q.probability,lock['threshold'])
        for key,value in rec.items():eq(split+'_metric_'+key,value,s[key])
        bt=pd.read_csv(final/('bootstrap_'+split+'.csv'),float_precision='round_trip')
        check(split+'_bootstrap_1000',len(bt)==1000,len(bt))
        check(split+'_bootstrap_replicates',np.array_equal(bt.replicate.to_numpy(),np.arange(1,1001)))
        bmetrics=[];bcal=[]
        calibration_prob=q.probability.to_numpy().astype(np.float32 if split=='validation' else np.float64)
        check(split+'_calibration_native_precision_score_roundtrip',np.array_equal(calibration_prob.astype(np.float64),q.probability.to_numpy()))
        for ix in cluster_draws(q.patient_key):
            yy=q.y.to_numpy()[ix];pp=q.probability.to_numpy()[ix]
            bmetrics.append(independent_metrics(yy,pp,lock['threshold']));bcal.append(simple_calibration(yy,calibration_prob[ix]))
        recomputed=pd.DataFrame(bmetrics);recalibrated=pd.DataFrame(bcal)
        for key in COUNTS+METRICS:
            lhs=recomputed[key].to_numpy();rhs=bt[key].to_numpy();ok=np.allclose(lhs,rhs,rtol=0,atol=2e-12,equal_nan=True)
            check(split+'_all1000_'+key,ok,float(np.nanmax(np.abs(lhs-rhs))) if np.isfinite(lhs-rhs).any() else 'all nonfinite')
        for key in METRICS:
            z=recomputed[key].dropna();lo,hi=z.quantile([.025,.975])
            eq(split+'_'+key+'_CI_lower',lo,s[key+'_lo']);eq(split+'_'+key+'_CI_upper',hi,s[key+'_hi'])
            eq(split+'_'+key+'_valid_bootstraps',len(z),s[key+'_bootstrap_valid'],tol=0)
        summaries.append(dict(split=split,**rec,n_linkage_keys=q.patient_key.nunique(),bootstrap_replicates=len(bt)))
        cal=pd.read_csv(final/('bootstrap_calibration_'+split+'.csv'))
        check(split+'_calibration_bootstrap_1000',len(cal)==1000,len(cal))
        # Direct calibration descriptors can be verified for every bootstrap
        # without fitting any predictive or recalibration model.
        csummary=pd.read_csv(final/'calibration_summary.csv').set_index('split').loc[split]
        direct=simple_calibration(q.y,calibration_prob)
        for key in recalibrated:
            eq(split+'_calibration_point_'+key,direct[key],csummary[key])
            check(split+'_calibration_all1000_'+key,np.allclose(cal[key],recalibrated[key],rtol=0,atol=2e-12,equal_nan=True))
        for key in ['brier','ece','calibration_intercept','calibration_slope','calibration_in_the_large','observed_event_rate','mean_predicted_risk','observed_expected_ratio']:
            z=cal[key].dropna();lo,hi=z.quantile([.025,.975])
            eq(split+'_calibration_'+key+'_CI_lower',lo,csummary[key+'_lo'])
            eq(split+'_calibration_'+key+'_CI_upper',hi,csummary[key+'_hi'])
            eq(split+'_calibration_'+key+'_valid',len(z),csummary[key+'_bootstrap_valid'],tol=0)
    selected=lock['features'];dictionary=pd.read_csv(project/'formal/analysis/descriptive/feature_dictionary.csv')
    check('selected_features_unique',len(set(selected))==len(selected)==lock['n_features'])
    check('selected_features_in_frozen_51',set(selected)<=set(dictionary.feature))
    # Preserving an observed measurement is stronger than merely retaining its rank.
    labs=dictionary.loc[dictionary.role=='raw lab','feature'].tolist()
    analysis_parsed_raw=pd.read_csv(project/'formal/input/cohort_observed.csv').set_index('patient_id')
    parser_precision=[]
    for name in ['development','validation']:
        imputed=pd.read_csv(final/('imputed_'+name+'.csv'),float_precision='round_trip')
        obs=rawindex.loc[imputed.patient_id,labs];analysis_obs=analysis_parsed_raw.loc[imputed.patient_id,labs]
        values=imputed[labs].to_numpy();mask=obs.notna().to_numpy()
        delta=np.abs(obs.to_numpy()[mask]-analysis_obs.to_numpy()[mask])
        bound=2*np.finfo(float).eps*np.maximum(1,np.abs(obs.to_numpy()[mask]))
        check(name+'_observed_values_preserved_exact_analysis_parser',np.array_equal(analysis_obs.to_numpy()[mask],values[mask]))
        check(name+'_CSV_parser_precision_only',np.all(delta<=bound),dict(max_absolute_difference=float(delta.max()),bound='2*float64_epsilon*max(1,abs(source))'))
        parser_precision.append(dict(split=name,max_absolute_difference=float(delta.max()),analysis_parser='pandas default, matching saved model input',reference_parser='pandas round_trip'))
        check(name+'_imputed_panel_finite',np.isfinite(values).all())
    # SHAP values must reconstruct the exact saved final probabilities.
    shap=pd.read_csv(final/'validation_shap_long.csv',float_precision='round_trip')
    val=pred[pred.split=='validation'].set_index('patient_id')
    check('shap_rows',len(shap)==450*len(selected) and set(shap.feature)==set(selected))
    totals=shap.groupby('patient_id').shap_value.sum()+shap.groupby('patient_id').base_value.first()
    check('shap_probability_reconstruction',np.allclose(expit(totals),val.loc[totals.index,'probability'],rtol=0,atol=1e-5))
    rank=pd.read_csv(final/'validation_shap_ranking.csv').set_index('feature')
    meanabs=shap.assign(abs_value=shap.shap_value.abs()).groupby('feature').abs_value.mean()
    check('shap_ranking_values',np.allclose(meanabs,rank.loc[meanabs.index,'mean_abs_shap'],rtol=0,atol=2e-12))
    # The primary threshold is unchanged in every main-model subgroup.
    sub=pd.read_csv(final/'subgroup_metrics.csv');check('subgroups_use_locked_threshold',(sub.threshold==lock['threshold']).all())
    check('all_requested_main_strata',set(sub.group)=={'B_vs_F','B_vs_J','female','male','18-39','40-59','60-74','75+'})
    # Full nested sensitivity is conditional on the globally selected XGBoost family.
    nested=project/'formal/analysis/selection/fixed_xgb_nested_oof.csv'
    if nested.exists():
        z=pd.read_csv(nested,float_precision='round_trip');check('nested_oof1072',len(z)==1072 and z.patient_id.is_unique)
        check('nested_only_development',set(z.patient_id)==set(raw.loc[raw.split=='development','patient_id']))
        check('nested_labels_alignment',np.array_equal(z.y,rawindex.loc[z.patient_id,'y']))
        frozen=pd.read_csv(project/'formal/input/frozen_outer_folds.csv').set_index('patient_id')
        check('nested_frozen_outer_fold_alignment',np.array_equal(z.outer_fold,frozen.loc[z.patient_id,'outer_fold']))
        check('nested_all5_outer_folds',set(z.outer_fold)=={1,2,3,4,5})
    elif strict:check('nested_outputs_available',False,str(nested))
    for fname in ['baseline_metrics.csv','ablation_metrics.csv','complete_case_fixed_metrics.csv','prevalence_scenarios.csv','dca_coordinates.csv']:
        check('required_'+fname,(final/fname).is_file())
    if (final/'baseline_metrics.csv').exists():
        baselines=pd.read_csv(final/'baseline_metrics.csv')
        check('all7_comparators_complete',set(baselines.model)=={'age_sex','selected_lab_only','selected_no_sex','selected_no_age','all51','all_labs_no_demographics','complete_case_retrain'})
    if (final/'ablation_metrics.csv').exists():
        ablations=pd.read_csv(final/'ablation_metrics.csv')
        check('all_selected_feature_ablations_complete',set(ablations.removed)==set(selected) and len(ablations)==len(selected))
    check('comparators_complete_marker',(final/'comparators_complete.json').is_file())
    failures=[r for r in checks if not r['pass_check']]
    summary=dict(status='PASS' if not failures else 'FAIL',checks=len(checks),failures=failures,source_directory=str(final),
      recomputed_primary_metrics=summaries,bootstrap_unit='patient_key clusters (hospital-verified patient linkage)',
      fixed_prediction_bootstrap=True,bootstrap_retrained=False,validation_independence_claim=False,
      calibration_precision='Validation probability reductions preserve native XGBoost float32; development repeat-average probabilities are float64. All score values round-trip exactly.',
      source_csv_parser_precision=parser_precision,
      scope='Numerical audit of saved current primary model predictions. Does not remove selection optimism. ICD classification and patient identity have been hospital-verified; this audit does not re-verify clinical labels.',
      source_hashes={f:hashlib.sha256((final/f).read_bytes()).hexdigest() for f in ['row_level_predictions.csv','primary_metrics.csv','locked_primary.json']})
    pd.DataFrame(checks).to_csv(output/'checks.csv',index=False)
    pd.DataFrame(summaries).to_csv(output/'recomputed_primary_metrics.csv',index=False)
    (output/'audit.json').write_text(json.dumps(clean(summary),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(clean({k:summary[k] for k in ['status','checks','failures','recomputed_primary_metrics']}),ensure_ascii=False,indent=2))
    if failures:raise SystemExit(1)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('project',type=Path);ap.add_argument('--final-dir',type=Path);ap.add_argument('--allow-incomplete-nested',action='store_true');args=ap.parse_args()
    run(args.project,args.final_dir,strict=not args.allow_incomplete_nested)
