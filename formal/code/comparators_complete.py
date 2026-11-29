"""Prespecified development-selected baselines, complete cases and ablations.

Validation scores never select parameters. All models, OOF predictions,
thresholds and trial records are retained. Paired intervals use the same frozen
anonymous linkage-key draws for both predictions; these keys are not asserted
to be independently verified patient identities.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
import joblib,numpy as np,pandas as pd,optuna
from sklearn.metrics import roc_auc_score
from evaluate import (ROOT,CFG,LAB,NBOOT,BSEED,FS,Prep,CompletePrep,indices,
                      read,js,write,bootstrap,bootstrap_rows,fit,prob,youden,bench)
from selection import setup,fit_job
from search_models import suggest


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def parent_guard():
    paths=[ROOT/'analysis/final/locked_primary.json',ROOT/'analysis/selection/full/prepared_folds.joblib',ROOT/'input/cohort_observed.csv',ROOT/'input/source_repeat_fold_assignments.csv',ROOT/'input/source_inner_fold_assignments.csv',ROOT/'code/evaluate.py',ROOT/'code/selection.py',ROOT/'code/comparators_complete.py']
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def paired_auc(frame,first,second,out,name):
    """Difference=first minus second, same records and bootstrap draws."""
    y=frame.y.to_numpy();first=np.asarray(first);second=np.asarray(second)
    point=roc_auc_score(y,first)-roc_auc_score(y,second) if len(np.unique(y))==2 else np.nan
    rows=[]
    if len(y):
        for b,ix in enumerate(bootstrap_rows(y,NBOOT,BSEED,frame.patient_key),1):
            if len(np.unique(y[ix]))<2:
                rows.append({'replicate':b,'difference':np.nan});continue
            rows.append({'replicate':b,'difference':roc_auc_score(y[ix],first[ix])-roc_auc_score(y[ix],second[ix])})
    z=pd.DataFrame(rows,columns=['replicate','difference']);write(out,'bootstrap_paired_'+name+'.csv',z)
    a=z.difference.dropna();lo,hi=a.quantile([.025,.975]).tolist() if len(a) else [np.nan,np.nan]
    return {'auc_difference':point,'ci_lower':lo,'ci_upper':hi,'bootstrap_valid':len(a),
            'bootstrap_requested':NBOOT,'bootstrap_unit':'frozen_linkage_key_cluster',
            'difference_direction':'comparator_or_ablation_minus_primary_on_identical_records'}


def complete_mask(frame):
    return frame[LAB].notna().all(1)&indices(frame[LAB],CFG['sixth_index']).notna().all(1)


def complete_folds(dd,seed):
    pr=CompletePrep(CFG).fit(dd);x=pr.transform(dd)
    # CompletePrep is stateless: no estimated parameter is fitted on heldout rows.
    rr=pd.read_csv(ROOT/'input/source_repeat_fold_assignments.csv')
    first=pd.read_csv(ROOT/'input/source_inner_fold_assignments.csv').query('context=="full"').set_index('patient_id').inner_fold
    f=[]
    for r,s in enumerate([seed,seed+1000,seed+2000],1):
        mapping=first if r==1 else rr.query('repeat==@r').set_index('patient_id').fold
        ids=dd.patient_id.map(mapping).to_numpy(dtype=int)
        for j in range(1,6):
            a,b=np.flatnonzero(ids!=j),np.flatnonzero(ids==j)
            assert dd.iloc[a].y.nunique()==dd.iloc[b].y.nunique()==2
            assert not set(dd.iloc[a].patient_key)&set(dd.iloc[b].patient_key)
            f.append((x.iloc[a],dd.y.to_numpy()[a],x.iloc[b],dd.y.to_numpy()[b],b,s+j-1,r-1))
    return f


def tune_comparator(folder,algorithm,features,folds,dd,initial,primary,grid,seed,workers):
    folder.mkdir(parents=True,exist_ok=True)
    lock={'algorithm':algorithm,'features':features,'budget':30,'anchors':[{},initial,primary,grid],
          'sampler_trials':26,'sampler':'TPE','sampler_seed':seed+711,'sampler_startup':10,
          'anchor_policy':'four eligible external incumbents; original comparator protocol, not added to sampler',
          'selection':'highest mean of15development-heldout-fold AUC; earliest candidate on exact tie',
          'validation_used':False,'data_sha256':digest(ROOT/'input/cohort_observed.csv'),
          'repeatfold_sha256':digest(ROOT/'input/source_repeat_fold_assignments.csv'),
          'code_sha256':digest(__file__),'parent_guard':parent_guard()}
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==lock
    else:js(folder/'protocol.json',lock)
    rows=read(folder/'trials.json') if (folder/'trials.json').exists() else []
    st=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed+711),pruner=optuna.pruners.NopPruner())
    for i,row in enumerate(rows):
        if i<4:assert row['params']==lock['anchors'][i]
        else:
            tr=st.ask();assert suggest(tr,algorithm,min(len(f[1]) for f in folds))==row['params'];st.tell(tr,row['mean_auc'])
    with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(folds,algorithm,{})) as pool:
        for i in range(len(rows),30):
            tr=None
            if i<4:params=lock['anchors'][i]
            else:tr=st.ask();params=suggest(tr,algorithm,min(len(f[1]) for f in folds))
            vals=list(pool.map(fit_job,[(j,params,features) for j in range(15)]));o=np.empty((3,len(dd)));coverage=np.zeros_like(o,dtype=int);auc=[]
            for j,a,q in vals:
                ix,r=folds[j][4],folds[j][-1];o[r,ix]=q;coverage[r,ix]+=1;auc.append(float(a))
            assert (coverage==1).all()
            filename=f'trial_{i:03d}.npz';np.savez_compressed(folder/filename,oof=o,mean_oof=o.mean(0))
            row={'trial':i,'entry':'anchor' if i<4 else 'sampler','params':params,'mean_auc':float(np.mean(auc)),'fold_auc':auc,'predictions_file':filename};rows.append(row);js(folder/'trials.json',rows)
            if tr is not None:st.tell(tr,row['mean_auc'])
            print('BASELINE_TUNE',folder.name,i+1,'/30',row['mean_auc'],flush=True)
    best=max(rows,key=lambda r:r['mean_auc']);q=np.load(folder/best['predictions_file'])['mean_oof'];return best,q,rows


def run(workers=4):
    D,V,O=bench.load(ROOT/'input/cohort_observed.csv');out=ROOT/'analysis/final';lk=read(out/'locked_primary.json');algorithm=lk['algorithm'];fs=lk['features'];primary=lk['params'];seed=lk['model_seed']
    original=joblib.load(out/'locked_model.joblib');pv=prob(original['model'],original['preprocessor'].transform(V)[fs])
    saved=pd.read_csv(out/'row_level_predictions.csv',float_precision='round_trip').query('split=="validation"').set_index('patient_id').loc[V.patient_id].probability.to_numpy();assert np.array_equal(pv,saved)
    initial=read(ROOT/'analysis/benchmark/checkpoints/full'/algorithm/'complete.json')['params'];grid=read(ROOT/'analysis/benchmark/checkpoints/full'/algorithm/'grid_best.json')['params']
    normal=joblib.load(ROOT/'analysis/selection/full/prepared_folds.joblib')
    specs=[('age_sex',['age_num','sex_male'],False),('selected_lab_only',[f for f in fs if f not in ['age_num','sex_male']],False),('selected_no_sex',[f for f in fs if f!='sex_male'],False),('selected_no_age',[f for f in fs if f!='age_num'],False),('all51',FS,False),('all_labs_no_demographics',FS[:-2],False),('complete_case_retrain',fs,True)]
    rows=[];pred=[];dev=[];paired=[];baseline_specs=[]
    for name,features,cc in specs:
        if not features:continue
        folder=out/'comparators'/name
        dd=D.loc[complete_mask(D)].reset_index(drop=True) if cc else D
        vv=V.loc[complete_mask(V)].reset_index(drop=True) if cc else V
        if (folder/'complete.json').exists():
            status=read(folder/'complete.json');assert status['code_sha256']==digest(__file__);assert status['parent_guard']==parent_guard();assert status['model_sha256']==digest(folder/'model.joblib');assert status['predictions_sha256']==digest(folder/'validation_predictions.csv')
            metric=read(folder/'metrics.json');prediction=pd.read_csv(folder/'validation_predictions.csv',float_precision='round_trip');dvo=pd.read_csv(folder/'development_oof.csv',float_precision='round_trip');spec=read(folder/'model_spec.json');pair=read(folder/'paired_auc.json')
        else:
            folds=complete_folds(dd,seed) if cc else normal
            best,q,trials=tune_comparator(folder,algorithm,features,folds,dd,initial,primary,grid,seed,workers)
            prep=CompletePrep(CFG).fit(dd) if cc else Prep(CFG,scope='demographic' if name=='age_sex' else 'all').fit(dd)
            x,z=prep.transform(dd),prep.transform(vv);model,warnings=fit(algorithm,best['params'],x[features],dd.y,seed);p=prob(model,z[features]);t=youden(dd.y,q)
            met,_=bootstrap(vv,p,t,folder,'validation');metric={'model':name,'n_features':len(features),'threshold':t,'mean_cv_auc':best['mean_auc'],**met}
            dmet,_=bootstrap(dd,q,t,folder,'development_oof');js(folder/'development_metrics.json',{'model':name,'threshold':t,**dmet})
            prediction=vv[['patient_id','patient_key','group','y']].assign(model=name,probability=p,threshold=t);dvo=dd[['patient_id','patient_key','group','y']].assign(model=name,probability=q,threshold=t)
            spec={'name':name,'algorithm':algorithm,'features':features,'n_features':len(features),'params':best['params'],'selected_trial':best['trial'],'mean_15fold_auc':best['mean_auc'],'threshold':t,'model_seed':seed,'development_n':len(dd),'validation_n':len(vv),'complete_case_definition':'43 observed rawlabs plus six finite observed ratios' if cc else None,'training_only_selection':True,'outer_model_warnings':len(warnings),'scope':'development-CV selected baseline; fixed candidate features, selection uncertainty not independently validated'}
            joblib.dump({'model':model,'preprocessor':prep,'features':features,'threshold':t,'algorithm':algorithm,'params':best['params'],'model_seed':seed},folder/'model.joblib');model.save_model(folder/'model.json');write(folder,'validation_predictions.csv',prediction);write(folder,'development_oof.csv',dvo);js(folder/'model_spec.json',spec);js(folder/'metrics.json',metric)
            mainp=pd.Series(pv,index=V.patient_id).loc[vv.patient_id].to_numpy();pair={'model':name,**paired_auc(vv,p,mainp,folder,name)};js(folder/'paired_auc.json',pair)
            js(folder/'complete.json',{'code_sha256':digest(__file__),'parent_guard':parent_guard(),'model_sha256':digest(folder/'model.joblib'),'predictions_sha256':digest(folder/'validation_predictions.csv'),'completed_trials':30})
        rows.append(metric);pred.append(prediction);dev.append(dvo);baseline_specs.append(spec);paired.append(pair)
        write(out,'baseline_metrics.csv',rows);write(out,'baseline_validation_predictions.csv',pd.concat(pred));write(out,'baseline_development_oof.csv',pd.concat(dev));write(out,'baseline_paired_auc.csv',paired);js(out/'baseline_specs.json',baseline_specs)
        print('COMPARATOR_DONE',name,metric['roc_auc'],flush=True)
    ccrow=[r for r in rows if r['model']=='complete_case_retrain'];ccpred=[r for r in pred if len(r) and r.model.iloc[0]=='complete_case_retrain']
    fixed=pd.read_csv(out/'complete_case_fixed_metrics.csv');fp=pd.read_csv(out/'complete_case_fixed_predictions.csv',float_precision='round_trip')
    write(out,'complete_case_metrics.csv',pd.concat([fixed,pd.DataFrame(ccrow)],ignore_index=True));write(out,'complete_case_predictions.csv',pd.concat([fp]+ccpred,ignore_index=True))
    # Fixed-hyperparameter leave-one-feature-out ablations retain the current
    # imputation donor panel. Only the classifier's input feature is removed.
    ab=[];abpred=[];abdev=[];abpair=[];prep=original['preprocessor'];x,z=prep.transform(D),prep.transform(V)
    for removed in fs:
        features=[f for f in fs if f!=removed]
        if not features:continue
        safe=removed.replace('/','_');folder=out/'ablations'/safe;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            state=read(folder/'complete.json');assert state['code_sha256']==digest(__file__);assert state['parent_guard']==parent_guard();assert state['model_sha256']==digest(folder/'model.joblib');assert state['predictions_sha256']==digest(folder/'validation_predictions.csv')
            metric=read(folder/'metrics.json');prediction=pd.read_csv(folder/'validation_predictions.csv',float_precision='round_trip');dvo=pd.read_csv(folder/'development_oof.csv',float_precision='round_trip');pair=read(folder/'paired_auc.json')
        else:
            with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(normal,algorithm,{})) as pool:
                vals=list(pool.map(fit_job,[(j,primary,features) for j in range(15)]))
            o=np.empty((3,len(D)));coverage=np.zeros_like(o,dtype=int);aa=[]
            for j,a,q0 in vals:
                ix,r=normal[j][4],normal[j][-1];o[r,ix]=q0;coverage[r,ix]+=1;aa.append(float(a))
            assert (coverage==1).all();q=o.mean(0);t=youden(D.y,q);model,warnings=fit(algorithm,primary,x[features],D.y,seed);p=prob(model,z[features]);met,_=bootstrap(V,p,t,folder,'validation');metric={'removed':removed,'n_features':len(features),'mean_cv_auc':float(np.mean(aa)),'threshold':t,**met}
            prediction=V[['patient_id','patient_key','group','y']].assign(removed=removed,probability=p,threshold=t);dvo=D[['patient_id','patient_key','group','y']].assign(removed=removed,probability=q,threshold=t)
            spec={'removed':removed,'algorithm':algorithm,'features':features,'params':primary,'threshold':t,'model_seed':seed,'retuned':False,'imputation_panel_unchanged':True,'fold_auc':aa,'outer_model_warnings':len(warnings)}
            joblib.dump({'model':model,'preprocessor':prep,'features':features,'threshold':t,'algorithm':algorithm,'params':primary,'model_seed':seed},folder/'model.joblib');model.save_model(folder/'model.json');write(folder,'validation_predictions.csv',prediction);write(folder,'development_oof.csv',dvo);js(folder/'model_spec.json',spec);js(folder/'metrics.json',metric)
            pair={'feature':removed,'removed':removed,**paired_auc(V,p,pv,folder,safe)};js(folder/'paired_auc.json',pair);js(folder/'complete.json',{'code_sha256':digest(__file__),'parent_guard':parent_guard(),'model_sha256':digest(folder/'model.joblib'),'predictions_sha256':digest(folder/'validation_predictions.csv')})
        ab.append(metric);abpred.append(prediction);abdev.append(dvo);abpair.append(pair)
        write(out,'ablation_metrics.csv',ab);write(out,'ablation_validation_predictions.csv',pd.concat(abpred));write(out,'ablation_development_oof.csv',pd.concat(abdev));write(out,'ablation_paired_auc.csv',abpair)
        print('ABLATION_DONE',removed,metric['roc_auc'],flush=True)
    js(out/'comparators_complete.json',{'baselines':len(rows),'ablations':len(ab),'bootstrap_iterations':NBOOT,'validation_used_for_parameter_selection':False,'code_sha256':digest(__file__)})


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);args=ap.parse_args();run(args.workers)
