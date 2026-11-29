"""Post-lock model evaluation. No validation-driven fitting/selection.
Can also evaluate a saved, explicitly labelled fixed-specification sensitivity model.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,joblib,numpy as np,pandas as pd,optuna
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve,precision_recall_curve
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT/'benchmark'))
from core import Prep,CompletePrep,indices,metrics,intervals,bootstrap_rows,calibration as core_calibration,prevalence_table,youden,METRIC_KEYS
from search_models import fit,prob,suggest
from selection import folds_repeated,FS,read,js
import round2_stageB as bench
CFG=bench.CFG; LAB=CFG['lab_features']; NBOOT=1000; BSEED=2029

def calibration(y,p,bins):
    points,summary=core_calibration(y,p,bins)
    y=np.asarray(y);p=np.asarray(p)
    summary.update({'observed_event_rate':float(y.mean()),'mean_predicted_risk':float(p.mean()),'observed_expected_ratio':float(y.sum()/p.sum()) if p.sum()>0 else np.nan})
    return points,summary

def write(out,name,data):pd.DataFrame(data).to_csv(out/name,index=False,float_format='%.17g')

def bootstrap(frame,p,t,out,name,grouped=True):
    y=frame.y.to_numpy();p=np.asarray(p);m=metrics(y,p,t);rows=[]
    if len(y):
        for i,ix in enumerate(bootstrap_rows(y,NBOOT,BSEED,frame.patient_key if grouped else None),1):rows.append({'replicate':i,**metrics(y[ix],p[ix],t)})
    bt=pd.DataFrame(rows,columns=['replicate']+list(m));write(out,'bootstrap_'+name+'.csv',bt)
    m.update({'bootstrap_unit':'frozen_linkage_key_cluster' if grouped else 'outcome_stratified_record','bootstrap_requested':NBOOT,'bootstrap_attempted':len(bt),'n_linkage_keys':int(frame.patient_key.nunique()) if grouped else len(frame)})
    for k in METRIC_KEYS:
        z=bt[k].dropna();lo,hi=z.quantile([.025,.975]).tolist() if len(z) else [np.nan,np.nan];m.update({k+'_lo':lo,k+'_hi':hi,k+'_bootstrap_valid':len(z)})
    return m,bt

def explain(m,algorithm,mat,fs,p):
    a=mat[fs];p=np.asarray(p);method='native TreeSHAP';scale='log_odds'
    if algorithm=='XGBoost':
        import xgboost as xgb
        sv=m.get_booster().predict(xgb.DMatrix(a,feature_names=fs),pred_contribs=True).astype(float);values,base=sv[:,:-1],sv[:,-1];rec=expit(values.sum(1)+base)
    elif algorithm=='LightGBM':
        sv=np.asarray(m.predict(a,pred_contrib=True),dtype=float);values,base=sv[:,:-1],sv[:,-1];rec=expit(values.sum(1)+base)
    else:
        # Exact probability telescoping over predetermined training-background substitutions.
        # This is a permutation SHAP approximation; each permutation preserves additivity.
        raise NotImplementedError('non-XGB/LGB explanation must use explain_general with a training reference')
    err=float(np.max(np.abs(rec-p)));assert err<1e-5,(algorithm,err);return values,base,method,scale,err

def explain_general(m,algorithm,mat,fs,p,training):
    if algorithm in ['XGBoost','LightGBM']:return explain(m,algorithm,mat,fs,p)
    # For all other models use interventional permutation attribution over 32 seeded
    # training reference rows/orders; telescoping in probability units.
    rng=np.random.default_rng(2029);xx=mat[fs]; yy=training[fs]; vals=np.zeros(xx.shape);base=np.zeros(len(xx)); n=32
    for j in range(n):
        ref=yy.iloc[rng.integers(len(yy))].to_numpy();z=pd.DataFrame(np.tile(ref,(len(xx),1)),columns=fs,index=xx.index);old=prob(m,z);base+=old/n
        for k in rng.permutation(len(fs)):
            z[fs[k]]=xx[fs[k]].to_numpy();new=prob(m,z);vals[:,k]+=(new-old)/n;old=new
    err=float(np.max(np.abs(base+vals.sum(1)-p)));assert err<1e-8;return vals,base,'32 seeded interventional permutation paths','probability',err

def dca(out,V,p):
    y=V.y.to_numpy();ts=np.unique(np.r_[np.arange(.01,.81,.01),.075]);w=ts/(1-ts);obs=float(y.mean());boot=list(bootstrap_rows(y,NBOOT,BSEED,V.patient_key));rows=[]
    for pi,adj in [(obs,False)]+[(k,True) for k in [.01,.02,.05,.10,.20]]:
        # Prior odds adjusted from DEVELOPMENT sampled prevalence, per prior project.
        source=dca.source_pi; q=expit(logit(np.clip(p,1e-9,1-1e-9))+logit(pi)-logit(source)) if adj else p
        def calc(yy,pp,bp):return bp*(pp[yy==1,None]>=ts).mean(0)-(1-bp)*(pp[yy==0,None]>=ts).mean(0)*w
        vals=calc(y,q,pi);all0=pi-(1-pi)*w;bn=[];ba=[]
        for ix in boot:
            yy=y[ix];pp=q[ix]
            if len(np.unique(yy))!=2:continue
            bp=pi if adj else yy.mean();bn.append(calc(yy,pp,bp));ba.append(bp-(1-bp)*w)
        bn=np.array(bn);ba=np.array(ba);lo,hi=np.quantile(bn,[.025,.975],axis=0);dl,dh=np.quantile(bn-ba,[.025,.975],axis=0)
        for j,t in enumerate(ts):rows.append({'scenario':'assumed_prevalence' if adj else 'observed_sample','target_prevalence':pi,'source_development_prevalence':source,'threshold':t,'model':vals[j],'lower':lo[j],'upper':hi[j],'test_all':all0[j],'test_none':0.,'delta_vs_test_all':vals[j]-all0[j],'delta_vs_test_all_lo':dl[j],'delta_vs_test_all_hi':dh[j],'bootstrap_valid':len(bn)})
    write(out,'dca_coordinates.csv',rows);write(out,'dca_low_thresholds.csv',[r for r in rows if r['threshold']<=.05+1e-12])

def evaluate(out,D,V,algorithm,fs,p,threshold,q,prep,m,tag):
    out.mkdir(parents=True,exist_ok=True);X=prep.transform(D);Z=prep.transform(V);pv=prob(m,Z[fs]);info=['patient_id','patient_key','group','y','age_num','sex_male'];write(out,'row_level_predictions.csv',pd.concat([D[info].assign(split='development_oof',probability=q,threshold=threshold,prediction=q>=threshold),V[info].assign(split='validation',probability=pv,threshold=threshold,prediction=pv>=threshold)]));rows=[];cal=[];cals=[];boots={}
    preservation=[]
    for name,raw,mat in [('development',D,X),('validation',V,Z)]:
        observed=raw[LAB].notna().to_numpy();assert np.array_equal(raw[LAB].to_numpy()[observed],mat[LAB].to_numpy()[observed])
        write(out,'imputed_'+name+'.csv',pd.concat([raw[['patient_id','patient_key','group','y']].reset_index(drop=True),mat.reset_index(drop=True)],axis=1))
        write(out,'missing_mask_'+name+'.csv',pd.concat([raw[['patient_id']].reset_index(drop=True),raw[LAB].isna().astype(int).reset_index(drop=True)],axis=1))
        preservation.append({'split':name,'observed_lab_values':int(observed.sum()),'changed_observed_values':0,'imputer_donor_rows':int(prep.imputer._fit_X.shape[0]),'scope':'full-development fitted preprocessing for saved final model only; CV uses separate fold-fitted preprocessing'})
    write(out,'imputation_preservation_audit.csv',preservation)
    for s,d,pp in [('development_oof',D,q),('validation',V,pv)]:
        a,bt=bootstrap(d,pp,threshold,out,s);rows.append({'split':s,'threshold':threshold,**a});boots[s]=bt
        fr,tr,thr=roc_curve(d.y,pp);write(out,s+'_roc.csv',dict(fpr=fr,tpr=tr,threshold=thr));prec,rec,_=precision_recall_curve(d.y,pp);write(out,s+'_pr.csv',dict(recall=rec,precision=prec))
        pts,c=calibration(d.y,pp,10);cal.extend({'split':s,**v} for v in pts)
        bc=pd.DataFrame([calibration(d.y.to_numpy()[ix],pp[ix],10)[1] for ix in bootstrap_rows(d.y,NBOOT,BSEED,d.patient_key)]);write(out,'bootstrap_calibration_'+s+'.csv',bc)
        for k in ['brier','ece','calibration_intercept','calibration_slope','calibration_in_the_large','observed_event_rate','mean_predicted_risk','observed_expected_ratio']:
            z=bc[k].dropna();c[k+'_lo'],c[k+'_hi']=z.quantile([.025,.975]).tolist();c[k+'_bootstrap_valid']=len(z)
        cals.append({'split':s,**c})
    write(out,'primary_metrics.csv',rows);write(out,'calibration_points.csv',cal);write(out,'calibration_summary.csv',cals)
    rs=[]
    for name,frame,pp in [('development_oof',D,q),('validation',V,pv)]:
        aa,_=bootstrap(frame,pp,threshold,out,'record_sensitivity_'+name,grouped=False);rs.append({'split':name,'threshold':threshold,**aa})
    write(out,'bootstrap_unit_sensitivity.csv',rs)
    val,base,method,scale,err=explain_general(m,algorithm,Z,fs,pv,X);write(out,'validation_shap_long.csv',dict(patient_id=np.repeat(V.patient_id.to_numpy(),len(fs)),feature=np.tile(fs,len(V)),value=Z[fs].to_numpy().ravel(),shap_value=val.ravel(),base_value=np.repeat(base,len(fs))));write(out,'validation_shap_ranking.csv',pd.DataFrame({'feature':fs,'mean_abs_shap':np.abs(val).mean(0)}).sort_values('mean_abs_shap',ascending=False));js(out/'shap_metadata.json',{'method':method,'scale':scale,'n':len(V),'n_features':len(fs),'max_probability_reconstruction_error':err,'analysis':tag})
    for name,mat in [('development',X),('validation',Z)]:
        for meth in ['pearson','spearman']:write(out,f'feature_correlations_{meth}_{name}.csv',mat[fs].corr(method=meth).reset_index(names='feature'))
    # All demographic and control-type strata use exactly the locked threshold.
    sub=[]
    masks=[('control_type','B_vs_F',V.group.isin(['B','F'])),('control_type','B_vs_J',V.group.isin(['B','J'])),('sex','female',V.sex_male==0),('sex','male',V.sex_male==1)]+[('age',f'{lo}-{hi-1}' if hi<1000 else '75+',V.age_num.ge(lo)&V.age_num.lt(hi)) for lo,hi in [(18,40),(40,60),(60,75),(75,1000)]]
    for cat,label,mask in masks:
        a,_=bootstrap(V.loc[mask],pv[mask],threshold,out,'subgroup_'+label);sub.append({'stratum':cat,'group':label,'threshold':threshold,**a,'small_class_warning':min(a['cases'],a['controls'])<5})
    write(out,'subgroup_metrics.csv',sub)
    meta=pd.read_csv(ROOT/'input/clinical_metadata.csv');meta=V[['patient_id']].merge(meta,on='patient_id',validate='one_to_one');clinical=[]
    for field in ['Clinical diagnosis (translated)','ICD-10 / reporting category','Clinical department (translated)','Care setting (inferred)']:
        for label in meta.loc[meta.group!='B',field].dropna().unique():
            ix=(meta.group!='B')&(meta[field]==label); n=int(ix.sum()); k=int((pv[ix]<threshold).sum()); clinical.append({'field':field,'category':label,'controls_n':n,'true_negative':k,'specificity':k/n,'note':'Control-only specificity at locked threshold; B metadata unavailable. Small n descriptive only.'})
    write(out,'clinical_control_specificity.csv',clinical)
    prev=pd.DataFrame(prevalence_table(V.y,pv,threshold,[.01,.02,.05,.10,.20]));bt=boots['validation']
    for i,row in prev.iterrows():
        pi=row.prevalence;se=bt.sensitivity;sp=bt.specificity;pp=pi*se/(pi*se+(1-pi)*(1-sp));nn=(1-pi)*sp/((1-pi)*sp+pi*(1-se))
        for k,z in [('ppv',pp),('npv',nn)]:prev.loc[i,k+'_lo'],prev.loc[i,k+'_hi']=z.quantile([.025,.975]).tolist()
    write(out,'prevalence_scenarios.csv',prev);dca.source_pi=float(D.y.mean());dca(out,V,pv)
    cc=V[LAB].notna().all(1)&indices(V[LAB],CFG['sixth_index']).notna().all(1); cm,_=bootstrap(V.loc[cc],pv[cc],threshold,out,'complete_case_fixed');write(out,'complete_case_fixed_metrics.csv',[{'model':'same_locked_model_complete_subset','threshold':threshold,'n_features':len(fs),**cm}]);write(out,'complete_case_fixed_predictions.csv',V.loc[cc,info].assign(model='same_locked_model_complete_subset',probability=pv[cc],threshold=threshold));print('EVALUATION_DONE',tag,rows[-1]['roc_auc'],flush=True)
    return X,Z,pv

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--fixed-prior-dir',type=Path);p.add_argument('--comparators',action='store_true');p.add_argument('--workers',type=int,default=4);a=p.parse_args();D,V,O=bench.load(ROOT/'input/cohort_observed.csv')
    if a.fixed_prior_dir:
        folder=a.fixed_prior_dir; lk=read(folder/'fixed_prior_spec_lock.json');m=joblib.load(folder/'fixed_prior_spec_model.joblib');pre=m['preprocessor'];model=m['model'];fs=m['features'];t=m['threshold'];q=pd.read_csv(folder/'fixed_prior_spec_development_oof.csv',float_precision='round_trip').set_index('patient_id').loc[D.patient_id].probability.to_numpy();out=folder/'fixed_prior_spec_details';evaluate(out,D,V,'XGBoost',fs,lk['params'],t,q,pre,model,'fixed_prior_specification_only');return
    folder=ROOT/'analysis/selection/full';lk=read(folder/'locked_primary.json');a0=read(ROOT/'analysis/selection/algorithm_selection.json');assert lk['algorithm']==a0['winner'] and lk['trials']==100;algo=lk['algorithm'];fs=lk['features'];params=lk['params'];t=lk['threshold'];seed=lk['model_seed'];q=pd.read_csv(folder/'development_oof.csv',float_precision='round_trip').set_index('patient_id').loc[D.patient_id].probability.to_numpy();pre=Prep(CFG).fit(D);model,_=fit(algo,params,pre.transform(D)[fs],D.y,seed);out=ROOT/'analysis/final';out.mkdir(parents=True,exist_ok=True);joblib.dump({'model':model,'preprocessor':pre,'features':fs,'threshold':t,'algorithm':algo,'params':params,'model_seed':seed,'analysis_role':'development_CV_selected_primary'},out/'locked_model.joblib');model.save_model(out/'xgboost_model.json');js(out/'locked_primary.json',lk);evaluate(out,D,V,algo,fs,params,t,q,pre,model,'development-CV selected primary; historically examined same-center internal validation')
    if a.comparators:
        from comparators_complete import run
        run(workers=a.workers)
if __name__=='__main__':main()
