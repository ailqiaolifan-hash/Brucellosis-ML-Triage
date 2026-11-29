"""Checkpointed full rerun following the locked updated-cohort benchmark.
Do not run post-benchmark selection until all 60 benchmark contexts complete.
The sole selection target is mean fold AUC, never the validation AUC.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,time,math,joblib,optuna,numpy as np,pandas as pd
import platform,importlib.metadata,tempfile
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parent.parent; BENCH=ROOT/'analysis/benchmark'; INPUT=ROOT/'input'; OUT=ROOT/'analysis/selection'; sys.path.insert(0,str(ROOT/'benchmark'))
import round2_stageB as bench
from search_models import fit,prob,suggest as suggest_original
from core import Prep,metrics,youden
from wide_xgb import WIDE_SPACE,wide_anchors,canonical,suggest as suggest_wide,frozen_trial
FS=bench.CFG['lab_features']+['NLR','LMR','PLR','SII','SIRI','NMR','age_num','sex_male']
optuna.logging.set_verbosity(optuna.logging.WARNING)

def read(p):return json.loads(Path(p).read_text())
def js(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',prefix=p.name+'.',suffix='.tmp',dir=p.parent,delete=False) as h:
        json.dump(bench.clean(x),h,indent=2,allow_nan=False);h.write('\n');h.flush();os.fsync(h.fileno());tmp=Path(h.name)
    os.replace(tmp,p)
def folds_repeated(d,c,seed):
    # First repeat uses the already frozen context-specific inner folds.
    # Additional full-development repeat assignments are restricted, not recomputed.
    f=[]; allrep=pd.read_csv(INPUT/'source_repeat_fold_assignments.csv');
    for r,s in enumerate([seed,seed+1000,seed+2000],1):
        if r==1: splits=list(bench.frozen_indices(d,c))
        else:
            m=allrep.query('repeat==@r').set_index('patient_id').fold; ids=d.patient_id.map(m).to_numpy(dtype=int)
            splits=[(np.flatnonzero(ids!=i),np.flatnonzero(ids==i)) for i in range(1,6)]
        for j,(tr,va) in enumerate(splits):
            a,b=d.iloc[tr],d.iloc[va]; assert a.y.nunique()==b.y.nunique()==2; assert not set(a.patient_key)&set(b.patient_key)
            p=Prep(bench.CFG).fit(a); x,z=p.transform(a),p.transform(b); assert list(x.columns)==FS; assert p.imputer._fit_X.shape[0]==len(tr)
            f.append((x,a.y.to_numpy(),z,b.y.to_numpy(),va,s+j,r-1))
    return f

_F=None;_N=None;_PARAM=None

def setup(f,n,p):
    global _F,_N,_PARAM;_F=f;_N=n;_PARAM=p
    threadpool_limits(limits=1)

def candidate(task):
    k,prev,added=task; fs=prev+[added]; aa=[]
    for a,ya,b,yb,ix,s,r in _F[:5]:
        m,_=fit(_N,_PARAM,a[fs],ya,s);aa.append(roc_auc_score(yb,prob(m,b[fs])))
    return {'k':k,'added':added,'features':fs,'fold_auc':aa,'mean_auc':float(np.mean(aa)),'sd_auc':float(np.std(aa,ddof=1)),'se_auc':float(np.std(aa,ddof=1)/np.sqrt(5))}

def fit_job(task):
    i,p,fs=task;a,ya,b,yb,ix,s,r=_F[i];m,_=fit(_N,p,a[fs],ya,s);q=prob(m,b[fs]);return i,roc_auc_score(yb,q),q

def select_and_tune(d,c,algorithm,p,grid,seed,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(__file__).with_name('wide_xgb.py')]+[ROOT/'benchmark'/n for n in ['core.py','search_models.py','round2_stageB.py','original_config.yaml','search_protocol.json']]+[INPUT/n for n in ['cohort_observed.csv','frozen_split.csv','frozen_outer_folds.csv','source_inner_fold_assignments.csv','source_repeat_fold_assignments.csv']]
    provenance={'file_sha256':{str(z.relative_to(ROOT)):bench.sha(z) for z in files},'python':platform.python_version(),'packages':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','xgboost','optuna','joblib']}}
    lock={'context':c,'algorithm':algorithm,'initial_params':p,'grid_params':grid,'seed':seed,'fold_policy':'frozen folds restricted to current records','candidate_features':FS,'selection':'complete 1..51 greedy then standard one-SE; mean fold AUC','data_sha256':bench.P['data_sha256'],'provenance':provenance}; lp=out/'selection_protocol.json'
    if lp.exists():assert read(lp)==lock
    else:js(lp,lock)
    cache=out/'prepared_folds.joblib'
    if cache.exists(): f=joblib.load(cache)
    else:
        f=folds_repeated(d,c,seed);bench.dump(cache,f)
    assert len(f)==15
    setup(f,algorithm,p)
    state=read(out/'greedy_state.json') if (out/'greedy_state.json').exists() else {'path':[],'candidates':[]}
    path,cand=state['path'],state['candidates'];assert len(cand)==sum(52-k for k in range(1,len(path)+1))
    with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(f,algorithm,p)) as pool:
        prev=path[-1]['features'] if path else []
        for k in range(len(path)+1,52):
            rows=list(pool.map(candidate,[(k,prev,a) for a in FS if a not in prev])); assert len(rows)==52-k
            win=max(rows,key=lambda r:r['mean_auc']); path.append(win);cand.extend(rows);prev=win['features'];js(out/'greedy_state.json',{'path':path,'candidates':cand});js(out/'greedy_path.json',path);js(out/'greedy_candidates.json',cand);print('GREEDY',c,algorithm,k,win['added'],win['mean_auc'],flush=True)
        assert len(cand)==1326 and len(path)==51
        peak=max(path,key=lambda r:r['mean_auc']); cutoff=peak['mean_auc']-peak['se_auc']; choice=next(r for r in path if r['mean_auc']>=cutoff-1e-12); fs=choice['features'];sel={'peak_k':peak['k'],'peak_mean_auc':peak['mean_auc'],'peak_se_auc':peak['se_auc'],'one_se_cutoff':cutoff,'one_se_k':choice['k'],'one_se_features':fs,'one_se_mean_auc':choice['mean_auc'],'path_complete':True,'candidate_evaluations':1326,'cv_fits':6630};js(out/'greedy_selection_locked.json',sel)
        pd.DataFrame([{**r,'delta_auc':r['mean_auc']-path[i-1]['mean_auc'] if i else None,'one_se_cutoff':cutoff,'selected':r['k']==choice['k'],**{f'fold{j+1}_auc':a for j,a in enumerate(r['fold_auc'])}} for i,r in enumerate(path)]).to_csv(out/'greedy_incremental_auc.csv',index=False)
        # XGBoost wide stage: 8 anchors and 92 sampler-generated configurations.
        # TPE has 18 total startup trials; early proposals can therefore be random.
        # If algorithm differs, use its original benchmark-specific search space,
        # 3 exact anchors and 97 TPE; this new budget is explicitly recorded.
        if algorithm=='XGBoost': anchors=wide_anchors(p,grid); startup=18; space=WIDE_SPACE
        else:anchors=[('inherited51',p),('default',{}),('grid',grid)];startup=18;space='algorithm-specific original benchmark Optuna search space (not XGBoost-wide)'
        tuneprot={'algorithm':algorithm,'features':fs,'n_candidates':100,'n_anchors':len(anchors),'n_sampler_proposals':100-len(anchors),'space':space,'sampler':'TPE','seed':seed,'startup':startup,'selection':'max mean of 15 held-out fold AUC','one_model_only':True,'no_pruning':True,'no_holdout_use':True,'seeds':[seed,seed+1000,seed+2000],'provenance':provenance}
        if (out/'tune_protocol.json').exists(): assert read(out/'tune_protocol.json')==tuneprot
        else:js(out/'tune_protocol.json',tuneprot)
        rows=read(out/'wide_trials.json') if (out/'wide_trials.json').exists() else []
        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=startup),pruner=optuna.pruners.NopPruner())
        # Deterministic replay of TPE proposals and outcomes, never fit a previous candidate twice.
        def proposal(t):return suggest_wide(t,WIDE_SPACE) if algorithm=='XGBoost' else suggest_original(t,algorithm,min(len(x[1]) for x in f))
        for i,row in enumerate(rows):
            if i<len(anchors):
                assert row['params']==(canonical(anchors[i][1]) if algorithm=='XGBoost' else anchors[i][1]);
                if algorithm=='XGBoost':study.add_trial(frozen_trial(row,WIDE_SPACE))
            else:
                tr=study.ask();assert proposal(tr)==row['params'];study.tell(tr,row['mean_cv_auc'])
        for i in range(len(rows),100):
            tr=None
            if i<len(anchors):name,params=anchors[i];params=canonical(params) if algorithm=='XGBoost' else params
            else:tr=study.ask();params=proposal(tr);name='TPE'
            vals=list(pool.map(fit_job,[(j,params,fs) for j in range(15)]));oo=np.empty((3,len(d)));auc=[];covered=np.zeros((3,len(d)),int)
            for j,a,q in vals:
                ix=f[j][4];r=f[j][-1];oo[r,ix]=q;covered[r,ix]+=1;auc.append(a)
            assert (covered==1).all();q=oo.mean(0); row={'trial':i,'candidate':name,'params':params,'mean_cv_auc':float(np.mean(auc)),'fold_auc':auc,'fold_sd':float(np.std(auc,ddof=1)),'average_oof_auc':float(roc_auc_score(d.y,q)),'predictions_file':f'trial_{i:03d}.npz'}
            np.savez_compressed(out/row['predictions_file'],oof=oo,mean_oof=q); rows.append(row); js(out/'wide_trials.json',rows)
            if tr is not None:study.tell(tr,row['mean_cv_auc'])
            elif algorithm=='XGBoost':study.add_trial(frozen_trial(row,WIDE_SPACE))
            print('TPE',c,algorithm,i+1,'/100',row['mean_cv_auc'],flush=True)
        best=max(rows,key=lambda r:r['mean_cv_auc']);pd.DataFrame(rows).to_csv(out/'wide_trials.csv',index=False); q=np.load(out/best['predictions_file'])['mean_oof'];t=youden(d.y,q)
        lock={**sel,'algorithm':algorithm,'params':best['params'],'features':fs,'n_features':len(fs),'best_trial':best['trial'],'mean_15fold_auc':best['mean_cv_auc'],'average3_oof_auc':best['average_oof_auc'],'threshold':t,'trials':100,'single_model_only':True,'scope':'fixed-specification postselection repeated CV, not complete nested algorithm/feature selection','fold_auc':best['fold_auc'],'model_seed':seed};js(out/'locked_primary.json',lock)
        d[['patient_id','patient_key','group','y','age_num','sex_male']].assign(probability=q).to_csv(out/'development_oof.csv',index=False,float_format='%.17g')
        return lock

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);ap.add_argument('--nested-full',action='store_true');ap.add_argument('--context',choices=['full','outer_1','outer_2','outer_3','outer_4','outer_5']);a=ap.parse_args()
    status=read(BENCH/'status.json');assert status['full_feature_contexts_complete']==status['full_feature_contexts_required']==60 and status['grid_evaluated']==status['grid_required'] and status['optuna_finished']==status['optuna_required'], 'Incomplete benchmark: do not select final algorithm'
    r=pd.read_csv(BENCH/'completed_nested_benchmark.csv');r=r.query('stage=="optuna"').sort_values('mean_outer_roc_auc',ascending=False,kind='stable');assert len(r)==10; winner=r.iloc[0].algorithm
    D,V,O=bench.load(INPUT/'cohort_observed.csv');ctx='full'; p=read(BENCH/'checkpoints'/ctx/winner/'complete.json')['params'];g=read(BENCH/'checkpoints'/ctx/winner/'grid_best.json')['params'];js(OUT/'algorithm_selection.json',{'rule':'max fresh five outer-fold mean AUC','winner':winner,'ranking':r.to_dict('records')});
    lock=None
    if a.context in [None,'full']:lock=select_and_tune(D,ctx,winner,p,g,11029,OUT/'full',a.workers)
    # Conditional fixed-family nested audit: each outer-training partition repeats
    # its own full greedy path, one-SE selection and 100 reduced trials.
    # Global algorithm-family selection used the earlier benchmark; this audit
    # does not independently validate that family-selection decision.
    if a.nested_full or (a.context and a.context!='full'):
        pieces=[];details=[]
        for i in range(1,6):
            c=f'outer_{i}'
            if a.context and a.context!=c:continue
            d,v,s=bench.context(D,O,c);n=winner;rr=read(BENCH/'checkpoints'/c/n/'complete.json');g=read(BENCH/'checkpoints'/c/n/'grid_best.json')['params'];lk=select_and_tune(d,c,n,rr['params'],g,s,OUT/c,a.workers);pr=Prep(bench.CFG).fit(d);m,_=fit(n,lk['params'],pr.transform(d)[lk['features']],d.y,s);q=prob(m,pr.transform(v)[lk['features']]);part=v[['patient_id','patient_key','y','group']].assign(probability=q,outer_fold=i,threshold=lk['threshold'],prediction=q>=lk['threshold']);part.to_csv(OUT/c/'outer_predictions.csv',index=False,float_format='%.17g');js(OUT/c/'outer_metrics.json',{'outer_fold':i,'algorithm':n,'features':lk['features'],'threshold':lk['threshold'],**metrics(v.y,q,lk['threshold'])});js(OUT/c/'outer_complete.json',{'predictions_sha256':bench.sha(OUT/c/'outer_predictions.csv'),'metrics_sha256':bench.sha(OUT/c/'outer_metrics.json')})
        if all((OUT/f'outer_{i}/outer_complete.json').exists() for i in range(1,6)):
            pieces=[pd.read_csv(OUT/f'outer_{i}/outer_predictions.csv',float_precision='round_trip') for i in range(1,6)];details=[read(OUT/f'outer_{i}/outer_metrics.json') for i in range(1,6)]
            pp=pd.concat(pieces);assert len(pp)==len(D) and pp.patient_id.is_unique;pp.to_csv(OUT/'fixed_xgb_nested_oof.csv',index=False,float_format='%.17g');js(OUT/'fixed_xgb_nested_summary.json',{'scope':'Full nested feature selection and tuning conditional on XGBoost family; global algorithm-family selection is not independently validated','mean_outer_auc':np.mean([r['roc_auc'] for r in details]),'sd_outer_auc':np.std([r['roc_auc'] for r in details],ddof=1),'pooled_oof_auc':roc_auc_score(pp.y,pp.probability),'details':details})
    print('SELECTION_LOCKED',lock,flush=True)
if __name__=='__main__':main()
