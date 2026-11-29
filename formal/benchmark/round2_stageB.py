#!/usr/bin/env python3
"""Checkpointed real-data benchmark; strict outer OOF, training-only search."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, json, time, pathlib, platform, importlib.metadata, traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,yaml,optuna,joblib
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
from core import Prep,prepared_folds,splits,indices,prob,DEM
from search_models import MODELS,GRIDS,SEARCH_DEFAULTS,grid_points,suggest,fit,scores
H=pathlib.Path(__file__).resolve().parent
P=json.loads((H/'search_protocol.json').read_text()); CFG=yaml.safe_load((H/'original_config.yaml').read_text()); CFG['compute']['threads']=1
SEED=P['seed']; BUDGET=P['full_trials']; optuna.logging.set_verbosity(optuna.logging.ERROR)
def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list,np.ndarray)):return [clean(x) for x in v]
    if isinstance(v,np.integer):return int(v)
    if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
    if isinstance(v,np.bool_):return bool(v)
    return v
def js(p,v):
    p=pathlib.Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(clean(v),indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def dump(p,v):
    q=p.with_suffix('.tmp');joblib.dump(v,q);q.replace(p)
def append(p,r):
    with open(p,'a') as f:f.write(json.dumps(clean(r),allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def readlog(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()] if p.exists() else []
def load(path):
    assert sha(path)==P['data_sha256'];assert sha(H/'frozen_split.csv')==P['split_sha256'];assert sha(H/'frozen_outer_folds.csv')==P['outer_folds_sha256']
    x=pd.read_csv(path,dtype={'patient_id':str,'patient_key':str});assert len(x)==1522 and x.patient_id.is_unique
    assert x.groupby('group').size().to_dict()=={'B':469,'F':421,'J':632};assert x.split.value_counts().to_dict()=={'development':1072,'validation':450}
    assert (x.age_num>=18).all() and x[DEM].notna().all().all() and (x.y==(x.group=='B').astype(int)).all()
    s=pd.read_csv(H/'frozen_split.csv').set_index('patient_id');assert set(s.index)==set(x.patient_id)
    assert (x.patient_id.map(s['split'])==x.split).all() and (x.patient_id.map(s.patient_key)==x.patient_key).all()
    d=x[x.split=='development'].sort_values('patient_id').reset_index(drop=True);v=x[x.split=='validation'].sort_values('patient_id').reset_index(drop=True)
    assert not set(d.patient_key)&set(v.patient_key)
    f=pd.read_csv(H/'frozen_outer_folds.csv').set_index('patient_id');assert set(f.index)==set(d.patient_id);o=d.patient_id.map(f.outer_fold).to_numpy(dtype=int)
    assert sha(H/'source_inner_fold_assignments.csv')==P['inner_folds_sha256']
    assert set(o)==set(range(1,6))
    for i in range(1,6):
        assert not set(d.loc[o==i,'patient_key'])&set(d.loc[o!=i,'patient_key'])
        assert d.loc[o==i,'y'].nunique()==2
    return d,v,o
def context(d,o,c):
    if c=='full':return d,None,SEED+9000
    i=int(c.split('_')[-1]);return d[o!=i].reset_index(drop=True),d[o==i].reset_index(drop=True),SEED+1000*i
def frozen_indices(x,c):
    ref=pd.read_csv(H/'source_inner_fold_assignments.csv')
    ref=ref[ref.context==c].set_index('patient_id').inner_fold
    assert set(ref.index)==set(x.patient_id) and ref.index.is_unique
    f=x.patient_id.map(ref).to_numpy(dtype=int)
    for j in range(1,6):
        it=np.flatnonzero(f!=j); iv=np.flatnonzero(f==j)
        assert len(it) and len(iv) and not set(x.iloc[it].patient_key)&set(x.iloc[iv].patient_key)
        assert x.iloc[it].y.nunique()==x.iloc[iv].y.nunique()==2
        yield it,iv

def frozen_prepared(x,c):
    f=[]
    for tr,va in frozen_indices(x,c):
        pr=Prep(CFG).fit(x.iloc[tr]); a=pr.transform(x.iloc[tr]); b=pr.transform(x.iloc[va]);
        f.append((a,x.iloc[tr].y.to_numpy(),b,x.iloc[va].y.to_numpy(),va))
    return f
CTXS=[f'outer_{i}' for i in range(1,6)]+['full']
def audit(path,out,d,v,o,imputed):
    labs=CFG['lab_features'];cols=labs+['NLR','LMR','PLR','SII','SIRI','NMR']+DEM;assert len(cols)==51 and CFG['preprocessing']['knn_neighbors']==15 and CFG['sixth_index']=='NMR'
    a={'input_sha256':sha(path),'split_sha256':sha(H/'frozen_split.csv'),'outer_folds_sha256':sha(H/'frozen_outer_folds.csv'),'records':1522,'development':1072,'validation':450,'development_keys':int(d.patient_key.nunique()),'validation_keys':int(v.patient_key.nunique()),'cross_partition_overlap':0,'repeated_keys':int((pd.concat([d,v]).patient_key.value_counts()>1).sum()),'conflict_keys':int((pd.concat([d,v]).groupby('patient_key').y.nunique()>1).sum()),'features':51,'seed':SEED,'knn_neighbors':15,'weights':'distance','NMR':'NEUT#/MONO#','outer_assignment_matches_previous':True}
    p=Prep(CFG).fit(d)
    old=pd.read_csv(imputed).set_index('patient_id') if imputed else None
    for sp,x in [('development',d),('validation',v)]:
        z=p.transform(x);assert list(z.columns)==cols;mask=x[labs].notna().to_numpy();assert np.array_equal(x[labs].to_numpy()[mask],z[labs].to_numpy()[mask])
        obs=indices(x[labs],'NMR');m=obs.notna()&x[obs.columns].notna();err=np.abs(obs.to_numpy()-x[obs.columns].to_numpy());assert np.all(err[m.to_numpy()]<1e-8)
        if old is not None:
            err=np.max(np.abs(old.loc[x.patient_id,labs].to_numpy()-z[labs].to_numpy()));assert err<1e-9;a[sp+'_imputation_max_abs_error']=err
    rec=[]
    for c in CTXS:
        x,t,seed=context(d,o,c);ids=np.zeros(len(x),int)
        for j,(it,iv) in enumerate(frozen_indices(x,c),1):
            assert not set(x.iloc[it].patient_key)&set(x.iloc[iv].patient_key);ids[iv]=j
            pr=Prep(CFG).fit(x.iloc[it]);z=pr.transform(x.iloc[iv]);assert z.shape[1]==51 and np.isfinite(z.to_numpy()).all()
        assert np.all(ids>0);rec.extend({'context':c,'patient_id':p,'inner_fold':int(j),'seed':seed} for p,j in zip(x.patient_id,ids))
    pd.DataFrame(rec).to_csv(out/'inner_fold_assignments.csv',index=False);a['all_30_inner_fold_checks_pass']=True
    js(out/'data_audit.json',a);js(out/'locked_protocol.json',{'protocol':P,'coarse_grids':GRIDS,'grid_fixed_parameters':SEARCH_DEFAULTS,'code_sha256':{n:sha(H/n) for n in ['search_models.py','round2_stageB.py','core.py','original_config.yaml','search_protocol.json']},'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','lightgbm','xgboost','catboost','optuna','shap','joblib']},'python':platform.python_version()});print('AUDIT PASSED',flush=True)
D=O=OUT=DEAD=None;CACHE={}
def init(d,o,out,deadline):
    global D,O,OUT,DEAD,CACHE
    D=d;O=o;OUT=pathlib.Path(out);DEAD=deadline;CACHE={};threadpool_limits(limits=1)
def stop():return (DEAD is not None and time.monotonic()>=DEAD) or (OUT/'STOP').exists()
def cache(c):
    if c not in CACHE:
        x,v,seed=context(D,O,c);y=x.y.to_numpy();f=frozen_prepared(x,c);pr=Prep(CFG).fit(x);CACHE[c]=(x,v,seed,y,f,pr.transform(x),pr.transform(v) if v is not None else None)
    return CACHE[c]
def pred(c,n,p):
    x,v,s,y,f,xt,xv=cache(c)
    if v is None:return {}
    m,w=fit(n,p,xt,y,s);z=prob(m,xv)
    return {'patient_id':v.patient_id.tolist(),'y':v.y.tolist(),'probability':z.tolist(),'outer_roc_auc':roc_auc_score(v.y,z),'outer_pr_auc':average_precision_score(v.y,z),'convergence_warnings_outer':len(w)}
def default_task(n):
    a=OUT/'defaults'/n;a.mkdir(parents=True,exist_ok=True)
    for c in CTXS[:-1]:
        p=a/(c+'.json')
        if p.exists():continue
        if stop():return
        js(p,pred(c,n,{}))
    print('DEFAULT COMPLETE',n,flush=True)
def ev(n,p,f,s):
    t=time.monotonic()
    try:
        a,_,w=scores(n,p,f,s);assert len(a)==5 and np.isfinite(a).all();return {'params':p,'state':'COMPLETE','fold_auc':a,'mean_auc':np.mean(a),'sd_auc':np.std(a,ddof=1),'convergence_warnings':len(w),'elapsed_s':time.monotonic()-t}
    except Exception as e:return {'params':p,'state':'FAIL','reason':str(e),'exception':type(e).__name__,'elapsed_s':time.monotonic()-t}
def tune(c,n):
    a=OUT/'checkpoints'/c/n;a.mkdir(parents=True,exist_ok=True);lp=a/'evaluations.jsonl';sf=a/'study.joblib';cp=a/'complete.json'
    if cp.exists() or stop():return
    x,v,s,y,f,xt,xv=cache(c);r=readlog(lp)
    if not any(q['stage']=='default_inner' for q in r):append(lp,{**ev(n,{},f,s),'stage':'default_inner'})
    done={q['grid_index'] for q in r if q['stage']=='grid'}
    for j,p in enumerate(grid_points(n)):
        if j in done:continue
        if stop():return
        append(lp,{**ev(n,p,f,s),'stage':'grid','grid_index':j})
    r=readlog(lp);good=[q for q in r if q['stage']=='grid' and q['state']=='COMPLETE'];assert good, 'No valid grid candidate';g=max(good,key=lambda q:q['mean_auc'])
    if not (a/'grid_best.json').exists():js(a/'grid_best.json',{**g,**pred(c,n,g['params'])});print('GRID COMPLETE',c,n,round(g['mean_auc'],5),flush=True)
    if stop():return
    if sf.exists():study=joblib.load(sf)
    else:
        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=s),pruner=optuna.pruners.NopPruner());study.enqueue_trial(g['params']);dump(sf,study)
    def obj(t):
        p=suggest(t,n,min(len(z[0]) for z in f));q=ev(n,p,f,s);t.set_user_attr('evaluation',clean(q))
        if q['state']!='COMPLETE':raise RuntimeError(q['reason'])
        return q['mean_auc']
    while sum(t.state.is_finished() for t in study.trials)<BUDGET[n]:
        if stop():return
        study.optimize(obj,n_trials=1,catch=(RuntimeError,ValueError));dump(sf,study)
    tt=trial_rows(study);good=[q for q in tt if q['state']=='COMPLETE'];assert good
    base=[q for q in r if q['stage']=='default_inner' and q['state']=='COMPLETE'];b=max(base+[g]+good,key=lambda q:q['mean_auc']);js(a/'optuna_trials.json',tt);js(cp,{**b,'grid_best_mean_auc':g['mean_auc'],'n_optuna_trials':len(tt),'n_optuna_valid':len(good),**pred(c,n,b['params'])});print('OPTUNA COMPLETE',c,n,round(b['mean_auc'],5),flush=True)
def trial_rows(s):
    return [{**t.user_attrs.get('evaluation',{'state':'FAIL','reason':'objective failed before result','params':t.params}),'stage':'optuna','trial':t.number,'sampled_params':t.params,'optuna_state':t.state.name} for t in s.trials if t.state.is_finished()]
def lane(tasks):
    for c,n in tasks:
        if stop():return
        try:tune(c,n)
        except Exception as e:
            a=OUT/'checkpoints'/c/n;a.mkdir(parents=True,exist_ok=True);js(a/'worker_error.json',{'exception':type(e).__name__,'reason':str(e),'traceback':traceback.format_exc()});print('ERROR',c,n,repr(e),flush=True)
def summary(out,d):
    rows=[];oof=[];pr=[];ledger=[]
    for n in MODELS:
        for st in ['default','grid','optuna']:
            fs=[out/'defaults'/n/(c+'.json') if st=='default' else out/'checkpoints'/c/n/('grid_best.json' if st=='grid' else 'complete.json') for c in CTXS[:-1]]
            if not all(f.exists() for f in fs):continue
            rec=[json.loads(f.read_text()) for f in fs];a=[r['outer_roc_auc'] for r in rec];b=[r['outer_pr_auc'] for r in rec];pp=[]
            for i,r in enumerate(rec,1):pp.extend({'algorithm':n,'stage':st,'outer_fold':i,'patient_id':p,'y':y,'probability':v} for p,y,v in zip(r['patient_id'],r['y'],r['probability']))
            z=pd.DataFrame(pp);assert len(z)==len(d) and z.patient_id.is_unique and set(z.patient_id)==set(d.patient_id);assert (z.y==z.patient_id.map(d.set_index('patient_id').y)).all();oof.extend(pp);rows.append({'algorithm':n,'stage':st,'n_folds':5,'n_oof':len(z),'mean_outer_roc_auc':np.mean(a),'sd_outer_roc_auc':np.std(a,ddof=1),'pooled_oof_roc_auc':roc_auc_score(z.y,z.probability),'mean_outer_pr_auc':np.mean(b),'pooled_oof_ap':average_precision_score(z.y,z.probability),'fold_auc':json.dumps(a)})
        for c in CTXS:
            q=out/'checkpoints'/c/n;r=readlog(q/'evaluations.jsonl');t=trial_rows(joblib.load(q/'study.joblib')) if (q/'study.joblib').exists() else [];g=[x for x in r if x['stage']=='grid'];valid=[x['mean_auc'] for x in g+t if x['state']=='COMPLETE'];ledger.extend({**x,'algorithm':n,'context':c,'params':json.dumps(x.get('params',{})),'fold_auc':json.dumps(x.get('fold_auc',[])),'sampled_params':json.dumps(x.get('sampled_params',{}))} for x in r+t);pr.append({'algorithm':n,'context':c,'grid_completed':len(g),'grid_budget':len(grid_points(n)),'optuna_finished':len(t),'optuna_budget':BUDGET[n],'optuna_valid':sum(x['state']=='COMPLETE' for x in t),'best_inner_auc_so_far':max(valid) if valid else None,'complete':(q/'complete.json').exists()})
    pd.DataFrame(rows).to_csv(out/'completed_nested_benchmark.csv',index=False);pd.DataFrame(oof).to_csv(out/'completed_outer_oof_predictions.csv',index=False);pd.DataFrame(ledger).to_csv(out/'all_completed_candidate_evaluations.csv',index=False);z=pd.DataFrame(pr);z.to_csv(out/'search_progress.csv',index=False)
    st={'stage':'B','full_feature_contexts_complete':int(z.complete.sum()),'full_feature_contexts_required':60,'grid_evaluated':int(z.grid_completed.sum()),'grid_required':int(z.grid_budget.sum()),'optuna_finished':int(z.optuna_finished.sum()),'optuna_required':int(z.optuna_budget.sum()),'holdout_model_predictions_created':False,'C_to_F_complete':False};js(out/'status.json',st);print(st,flush=True)
    if rows:print(pd.DataFrame(rows)[['algorithm','stage','mean_outer_roc_auc','pooled_oof_roc_auc']].to_string(index=False),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--previous-imputed');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--budget-seconds',type=int,default=0);p.add_argument('--phase',choices=['defaults','search','all','summary'],default='all');p.add_argument('--focus',choices=['balanced','fast'],default='balanced');a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);d,v,o=load(a.input)
    if a.phase=='summary':summary(out,d);return
    if not (out/'data_audit.json').exists():audit(a.input,out,d,v,o,a.previous_imputed)
    else:
        old=json.loads((out/'locked_protocol.json').read_text());assert old['protocol']==P
        for n,h in old['code_sha256'].items():assert sha(H/n)==h,'Changed locked code: '+n
    deadline=time.monotonic()+a.budget_seconds if a.budget_seconds else None
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(d,o,out,deadline)) as ex:
        if a.phase in ['defaults','all']:
            order=['XGBoost','LightGBM','RandomForest','GradientBoosting','MLP','AdaBoost','LogisticRegression','KNN','DecisionTree','NaiveBayes'];fs=[ex.submit(default_task,n) for n in order]
            for f in as_completed(fs):
                try:f.result()
                except Exception as e:print('DEFAULT ERROR',repr(e),flush=True)
        if a.phase in ['search','all']:
            sets=[['LightGBM','RandomForest'],['GradientBoosting'],['XGBoost','MLP','AdaBoost'],['NaiveBayes','DecisionTree','KNN','LogisticRegression']]
            if a.focus=='fast':sets=[['NaiveBayes','RandomForest'],['DecisionTree','GradientBoosting'],['KNN','XGBoost','MLP'],['LogisticRegression','LightGBM','AdaBoost']]
            fs=[ex.submit(lane,[(c,n)]) for c in CTXS for n in MODELS]
            for f in as_completed(fs):f.result()
    summary(out,d)
if __name__=='__main__':main()
