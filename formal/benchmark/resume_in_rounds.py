#!/usr/bin/env python3
"""Scheduling-only wrapper. Complete the original grid for all outer contexts first,
then advance the same original Optuna studies in fixed increments. Never write a
completion marker at less than the locked trial count. Model/search code unchanged.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,time,pathlib,json,joblib
from concurrent.futures import ProcessPoolExecutor,as_completed
import round2_stageB as b

CURRENT=None
TARGET=None
N_FINISHED=0
ORIG_STOP=b.stop
ORIG_DUMP=b.dump

def stop_round():
    if ORIG_STOP():return True
    if CURRENT is None or TARGET is None:return False
    c,n=CURRENT
    if TARGET==0:return (b.OUT/'checkpoints'/c/n/'grid_best.json').exists()
    return N_FINISHED>=TARGET and TARGET<b.BUDGET[n]

def count_dump(p,v):
    global N_FINISHED
    ORIG_DUMP(p,v)
    if p.name=='study.joblib':N_FINISHED=sum(t.state.is_finished() for t in v.trials)

def task(c,n,target):
    global CURRENT,TARGET,N_FINISHED
    CURRENT=(c,n);TARGET=min(target,b.BUDGET[n]) if target is not None else None
    p=b.OUT/'checkpoints'/c/n/'study.joblib'
    N_FINISHED=sum(t.state.is_finished() for t in joblib.load(p).trials) if p.exists() else 0
    b.stop=stop_round;b.dump=count_dump
    try:b.tune(c,n)
    finally:b.stop=ORIG_STOP;b.dump=ORIG_DUMP;CURRENT=TARGET=None

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--budget-seconds',type=int,default=0);p.add_argument('--max-round',type=int,default=150);a=p.parse_args()
    out=pathlib.Path(a.out);d,v,o=b.load(a.input)
    old=json.loads((out/'locked_protocol.json').read_text());assert old['protocol']==b.P
    for n,h in old['code_sha256'].items():assert b.sha(b.H/n)==h,'Changed locked code: '+n
    deadline=time.monotonic()+a.budget_seconds if a.budget_seconds else None
    order=['GradientBoosting','RandomForest','AdaBoost','MLP','XGBoost','LightGBM','LogisticRegression','DecisionTree','KNN','NaiveBayes']
    # Grids first: submit longer jobs first for efficient balancing. Full discovery
    # is not needed for the outer ranking, and is scheduled after outer search.
    with ProcessPoolExecutor(max_workers=a.workers,initializer=b.init,initargs=(d,o,out,deadline)) as ex:
        for target in [0,10,20,40,60,100,150]:
            if target>a.max_round:break
            if (deadline and time.monotonic()>=deadline) or (out/'STOP').exists():break
            print('ROUND START',target,flush=True)
            tasks=[(c,n,target) for n in order for c in b.CTXS[:-1]]
            futures=[ex.submit(task,*t) for t in tasks]
            for f in as_completed(futures):f.result()
            b.summary(out,d)
            print('ROUND END',target,flush=True)
        if a.max_round>=150 and not ((deadline and time.monotonic()>=deadline) or (out/'STOP').exists()):
            futures=[ex.submit(task,'full',n,None) for n in order]
            for f in as_completed(futures):f.result()
    b.summary(out,d)
if __name__=='__main__':main()
