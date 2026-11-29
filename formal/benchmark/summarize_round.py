#!/usr/bin/env python3
"""A separate, common-budget progress comparison from the first N finished
Optuna trials and original grid/default candidates. Never a full-budget result.
Uses the same fold-local preprocessing; no validation prediction or selection.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,pathlib,json,joblib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
import round2_stageB as b

def fold_result(c,n,limit):
    q=b.OUT/'checkpoints'/c/n
    if not (q/'grid_best.json').exists() or not (q/'study.joblib').exists(): return None
    trials=sorted(b.trial_rows(joblib.load(q/'study.joblib')),key=lambda x:x['trial'])
    if len(trials)<limit:return None
    r=b.readlog(q/'evaluations.jsonl')
    selected=max([x for x in r+trials[:limit] if x['state']=='COMPLETE'],key=lambda x:x['mean_auc'])
    p=b.pred(c,n,selected['params'])
    return {'algorithm':n,'context':c,'first_n_tpe':limit,'selected_stage':selected['stage'],'trial':selected.get('trial'),'params':selected['params'],'inner_auc':selected['mean_auc'],**p}

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--out',required=True);p.add_argument('--n',type=int,default=10);p.add_argument('--report-dir',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    out=pathlib.Path(a.out);dst=pathlib.Path(a.report_dir);dst.mkdir(parents=True,exist_ok=True)
    d,v,o=b.load(a.input); tasks=[]
    for n in b.MODELS:
        fs=[out/'checkpoints'/c/n/'study.joblib' for c in b.CTXS[:-1]]
        if all(f.exists() and len(b.trial_rows(joblib.load(f)))>=a.n for f in fs):tasks.extend((c,n,a.n) for c in b.CTXS[:-1])
    rec=[]
    if tasks:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=b.init,initargs=(d,o,out,None)) as ex:
            fs=[ex.submit(fold_result,*t) for t in tasks]
            for f in as_completed(fs):rec.append(f.result())
    b.js(dst/'selected_fold_results.json',rec)
    rows=[];pred=[]
    for n in b.MODELS:
        rr=sorted([r for r in rec if r and r['algorithm']==n],key=lambda r:r['context'])
        if len(rr)!=5:continue
        pp=pd.DataFrame([{'algorithm':n,'outer_fold':i,'patient_id':k,'y':y,'probability':p} for i,r in enumerate(rr,1) for k,y,p in zip(r['patient_id'],r['y'],r['probability'])])
        assert len(pp)==len(d) and pp.patient_id.is_unique and set(pp.patient_id)==set(d.patient_id)
        assert (pp.y==pp.patient_id.map(d.set_index('patient_id').y)).all()
        assert (pp.outer_fold==pp.patient_id.map(pd.Series(o,index=d.patient_id))).all()
        aa=[roc_auc_score(r['y'],r['probability']) for r in rr];assert np.allclose(aa,[r['outer_roc_auc'] for r in rr],rtol=0,atol=1e-12)
        pred.append(pp);rows.append({'algorithm':n,'budget_label':f'grid_default_and_first_{a.n}_Optuna_trials_only','mean_outer_roc_auc':np.mean(aa),'sd_outer_roc_auc':np.std(aa,ddof=1),'pooled_oof_roc_auc':roc_auc_score(pp.y,pp.probability),'pooled_oof_ap':average_precision_score(pp.y,pp.probability),'fold_auc':json.dumps(aa)})
    if rows:
        table=pd.DataFrame(rows).sort_values('mean_outer_roc_auc',ascending=False);table.to_csv(dst/'ranking.csv',index=False,float_format='%.17g');pd.concat(pred).to_csv(dst/'oof.csv',index=False,float_format='%.17g');print(table.to_string(index=False))
    b.js(dst/'status.json',{'algorithms_complete':len(rows),'required':10,'common_optuna_trials':a.n,'full_protocol_complete':False,'validation_used':False})
if __name__=='__main__':main()
