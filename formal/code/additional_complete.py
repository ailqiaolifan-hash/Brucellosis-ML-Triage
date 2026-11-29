"""Held-out candidate SHAP, separate SHAP top-k comparison and extra metrics.

Primary selection remains greedy+one-SE. The global SHAP-order curve is
descriptive and never changes the primary model. No validation-based selection.
"""
from concurrent.futures import ProcessPoolExecutor
from evaluate import *
from selection import setup,fit_job


def crossfit(d,o,algo,out):
    fs=FS;rows=[];errs=[];preds=[];sources=[]
    source=pd.read_csv(ROOT.parent/'ten_model_verified/ten_model_oof.csv',float_precision='round_trip').query('algorithm==@algo').set_index('patient_id')
    for i in range(1,6):
        c=f'outer_{i}';train,held,seed=bench.context(d,o,c);source_file=ROOT/'analysis/benchmark/checkpoints'/c/algo/'complete.json';params=read(source_file)['params']
        prep=Prep(CFG).fit(train);x,z=prep.transform(train),prep.transform(held);m,_=fit(algo,params,x[fs],train.y,seed);p=prob(m,z[fs])
        expected=source.loc[held.patient_id].probability.to_numpy();assert np.array_equal(p,expected),(c,float(np.max(np.abs(p-expected))))
        val,base,method,scale,err=explain_general(m,algo,z,fs,p,x);errs.append(err)
        rows.append(pd.DataFrame({'patient_id':np.repeat(held.patient_id.to_numpy(),len(fs)),'fold':i,'feature':np.tile(fs,len(held)),'value':z[fs].to_numpy().ravel(),'shap_value':val.ravel(),'base_value':np.repeat(base,len(fs))}))
        preds.append(held[['patient_id','patient_key','y','group']].assign(outer_fold=i,probability=p))
        sources.append({'fold':i,'algorithm':algo,'seed':seed,'params':params,'source_sha256':bench.sha(source_file),'training_records':len(train),'heldout_records':len(held),'max_probability_replay_error':float(np.max(np.abs(p-expected))),'max_shap_reconstruction_error':err})
    data=pd.concat(rows,ignore_index=True);assert len(data)==len(d)*51 and not data[['patient_id','feature']].duplicated().any();write(out,'cross_fitted_shap_long.csv',data)
    ranking=data.assign(abs_shap=data.shap_value.abs()).groupby('feature').abs_shap.mean().reindex(fs).rename('mean_abs_shap').reset_index();ranking['original_order']=np.arange(len(fs));ranking=ranking.sort_values(['mean_abs_shap','original_order'],ascending=[False,True],kind='stable');ranking['rank']=np.arange(1,len(fs)+1);write(out,'cross_fitted_shap_ranking.csv',ranking)
    write(out,'cross_fitted_shap_predictions.csv',pd.concat(preds));js(out/'cross_fitted_shap_metadata.json',{'algorithm':algo,'method':method,'scale':scale,'role':'held-out51candidate explanation and separate SHAP-order comparison; not greedy ordering','hyperparameter_scope':'each outer-trained51feature model uses its own innerCV-selected parameters','family_scope':'XGBoost chosen globally in preceding benchmark; familyselection not independently validated','n':len(d),'n_features':51,'max_probability_reconstruction_error':max(errs),'all_probabilities_replay_completed_benchmark':True,'sources':sources,'code_sha256':bench.sha(__file__)})
    return ranking.feature.tolist()


def shap_topk(d,algo,order,out,workers):
    folder=out/'shap_topk';folder.mkdir(exist_ok=True);folds=joblib.load(ROOT/'analysis/selection/full/prepared_folds.joblib');params=read(ROOT/'analysis/benchmark/checkpoints/full'/algo/'complete.json')['params']
    protocol={'algorithm':algo,'features_in_shap_order':order,'params':params,'selection_rule':'standardOneSE on fivefoldmean AUC','curve_scope':'global cross-fitted SHAP ranking then fixed-parameter developmentCV; descriptive postranking curve, not independently nested performance','primary_model_changed':False,'code_sha256':bench.sha(__file__),'rank_sha256':bench.sha(out/'cross_fitted_shap_ranking.csv'),'foldcache_sha256':bench.sha(ROOT/'analysis/selection/full/prepared_folds.joblib')}
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==protocol
    else:js(folder/'protocol.json',protocol)
    rows=read(folder/'curve.json') if (folder/'curve.json').exists() else []
    with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(folds,algo,{})) as pool:
        for k in range(len(rows)+1,52):
            features=order[:k];vals=list(pool.map(fit_job,[(i,params,features) for i in range(5)]));auc=[float(a) for i,a,p in vals]
            rows.append({'k':k,'added':features[-1],'features':features,'fold_auc':auc,'mean_auc':float(np.mean(auc)),'sd_auc':float(np.std(auc,ddof=1)),'se_auc':float(np.std(auc,ddof=1)/np.sqrt(5))});js(folder/'curve.json',rows);print('SHAP_TOPK',k,rows[-1]['mean_auc'],flush=True)
    peak=max(rows,key=lambda r:r['mean_auc']);cut=peak['mean_auc']-peak['se_auc'];selected=next(r for r in rows if r['mean_auc']>=cut-1e-12)
    write(out,'shap_topk_curve.csv',[{**r,'one_se_cutoff':cut,'selected':r['k']==selected['k']} for r in rows]);js(out/'shap_topk_selection.json',{'peak_k':peak['k'],'peak_mean_auc':peak['mean_auc'],'peak_se_auc':peak['se_auc'],'one_se_cutoff':cut,'one_se_k':selected['k'],'one_se_features':selected['features'],'one_se_mean_auc':selected['mean_auc'],'role':'separate descriptive development-only comparison; does not replace primary greedy selection'})


def tables(d,out):
    data=pd.read_csv(ROOT.parent/'ten_model_verified/ten_model_oof.csv',float_precision='round_trip');assert data.algorithm.nunique()==10
    s3=[];s4=[]
    for name,frame in data.groupby('algorithm'):
        assert len(frame)==len(d) and frame.patient_id.is_unique
        if 'patient_key' not in frame:frame=frame.merge(d[['patient_id','patient_key']],on='patient_id',validate='one_to_one')
        p=frame.probability.to_numpy();t=youden(frame.y,p);metric,_=bootstrap(frame,p,t,out,'benchmark_'+name);fold=pd.DataFrame([metrics(g.y,g.probability,t) for _,g in frame.groupby('outer_fold')])
        s3.extend({'algorithm':name,'metric':key,'mean':fold[key].mean(),'sd':fold[key].std(ddof=1),'se':fold[key].std(ddof=1)/np.sqrt(5),'threshold_pooled':t,'scope':'51feature benchmark; thresholded metrics use pooledOOF-selected threshold'} for key in METRIC_KEYS)
        s4.extend({'algorithm':name,'metric':key,'estimate':metric[key],'ci_lower':metric[key+'_lo'],'ci_upper':metric[key+'_hi'],'valid_bootstrap':metric[key+'_bootstrap_valid'],'threshold_pooled':t,'scope':'conditional bootstrap of saved outerOOF predictions; no selection-optimism correction'} for key in METRIC_KEYS)
    write(out,'Table_S3.csv',s3);write(out,'Table_S4.csv',s4)


def nested_summary(d,out):
    source=ROOT/'analysis/selection/fixed_xgb_nested_oof.csv'
    if not source.exists():return
    frame=pd.read_csv(source,float_precision='round_trip').set_index('patient_id').loc[d.patient_id].reset_index();assert len(frame)==len(d)
    y=frame.y.to_numpy();p=frame.probability.to_numpy();t=frame.threshold.to_numpy();point=metrics(y,p,t);rows=[]
    # Each held-out record retains its own outer-training-selected threshold.
    for b,ix in enumerate(bootstrap_rows(y,NBOOT,BSEED,d.patient_key),1):rows.append({'replicate':b,**metrics(y[ix],p[ix],t[ix])})
    bt=pd.DataFrame(rows);write(out,'bootstrap_conditional_nested_oof.csv',bt)
    for key in METRIC_KEYS:
        values=bt[key].dropna();point[key+'_lo'],point[key+'_hi']=values.quantile([.025,.975]).tolist();point[key+'_bootstrap_valid']=len(values)
    write(out,'conditional_nested_metrics.csv',[{'split':'conditional_fixed_XGBoost_nested_oof','threshold_rule':'outer-training-specific OOF Youden','scope':'feature selection and parameter tuning nested; algorithmfamily selection conditional','bootstrap_unit':'frozen_linkage_key_cluster',**point}]);write(out,'conditional_nested_predictions.csv',frame)


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=1);parser.add_argument('--nested-only',action='store_true');args=parser.parse_args();d,v,o=bench.load(ROOT/'input/cohort_observed.csv');out=ROOT/'analysis/final';out.mkdir(exist_ok=True,parents=True)
    if args.nested_only:nested_summary(d,out)
    else:
        lock=read(ROOT/'analysis/selection/full/locked_primary.json');algo=lock['algorithm'];order=crossfit(d,o,algo,out);shap_topk(d,algo,order,out,args.workers);tables(d,out);nested_summary(d,out);js(out/'additional_complete.json',{'cross_fitted_shap':True,'shap_topk_points':51,'benchmark_bootstrap':1000,'primary_model_changed':False,'code_sha256':bench.sha(__file__)})


if __name__=='__main__':main()
