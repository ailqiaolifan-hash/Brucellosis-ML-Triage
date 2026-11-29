#!/usr/bin/env python3
"""Independent saved-output audit; loads/predicts saved models but never fits."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import sys,json,hashlib,traceback
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve

PROJECT=Path(__file__).resolve().parent.parent
FORMAL=PROJECT/"formal"
OUT=FORMAL/"analysis/exploratory_validation_selected"
sys.path.insert(0,str(FORMAL/"benchmark"))
KEYS=["roc_auc","pr_auc","accuracy","sensitivity","specificity","ppv","npv","f1","balanced_accuracy","brier"]

def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def youden(y,p):
    f,t,th=roc_curve(y,p,drop_intermediate=False);finite=np.isfinite(th);j=t-f
    return float(th[finite&np.isclose(j,j[finite].max(),atol=1e-12,rtol=0)].min())
def metrics(y,p,t):
    y=np.asarray(y);p=np.asarray(p);pred=p>=t
    tp=int(((y==1)&pred).sum());fn=int(((y==1)&~pred).sum())
    fp=int(((y==0)&pred).sum());tn=int(((y==0)&~pred).sum())
    div=lambda a,b: a/b if b else np.nan
    se=div(tp,tp+fn);sp=div(tn,tn+fp)
    return dict(n=len(y),cases=tp+fn,controls=tn+fp,tn=tn,fp=fp,fn=fn,tp=tp,
        roc_auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan,
        pr_auc=float(average_precision_score(y,p)) if len(np.unique(y))==2 else np.nan,
        accuracy=div(tp+tn,len(y)),sensitivity=se,specificity=sp,ppv=div(tp,tp+fp),
        npv=div(tn,tn+fn),f1=div(2*tp,2*tp+fp+fn),balanced_accuracy=(se+sp)/2,
        brier=float(np.mean((y-p)**2)) if len(y) else np.nan)
def draws(groups,n=1000,seed=2029):
    g=np.asarray(groups);unique=np.unique(g);members=[np.flatnonzero(g==x) for x in unique]
    rng=np.random.default_rng(seed)
    for i in range(n):
        yield np.concatenate([members[j] for j in rng.integers(len(members),size=len(members))])
def credit(y,p):
    y=np.asarray(y);n1=int((y==1).sum());n0=int((y==0).sum())
    n=2*rankdata(p,method="average")[y==1].sum()-n1*(n1+1)
    assert float(n).is_integer()
    return int(n),int(n)/(2*n1*n0)

def main():
    checks=[];hashes={}
    def ck(ok,name):checks.append({"check":name,"passed":bool(ok)})
    def close(a,b,name,tol=1e-12):ck(np.allclose(a,b,atol=tol,rtol=0,equal_nan=True),name)
    result={}
    try:
        data=pd.read_csv(FORMAL/"input/cohort_observed.csv")
        D=data.query('split=="development"').sort_values("patient_id").reset_index(drop=True)
        V=data.query('split=="validation"').sort_values("patient_id").reset_index(drop=True)
        ck(len(D)==1072 and len(V)==450,"frozen sizes")
        ck(V.group.value_counts().to_dict()=={"J":187,"B":140,"F":123},"unchanged450 groups")
        ck(not set(D.patient_key)&set(V.patient_key),"development/450 linkage-key separation")
        trials=read(FORMAL/"analysis/selection/full/wide_trials.json")
        mainlock=read(FORMAL/"analysis/selection/full/locked_primary.json")
        lock=read(OUT/"selected_parameters_and_threshold.json")
        guard=read(OUT/"source_version_guard.json");immut=read(OUT/"primary_immutability_audit.json")
        digest=hashlib.sha256(json.dumps(guard,sort_keys=True).encode()).hexdigest()
        ck(len(trials)==100 and [r["trial"] for r in trials]==list(range(100)),"exact100 frozen source trials")
        ck(lock["source_trial_count"]==100 and lock["no_additional_search"],"no additional search")
        ck(lock["source_guard_sha256"]==digest,"source guard digest")
        ck(immut["status"]=="PASS" and immut["operation_status"]=="complete","completed immutability audit")
        ck(immut["all_protected_source_files_unchanged"] and immut["sha256_before"]==immut["sha256_after"]==guard["source_sha256"],"protected sources before/after identical")
        for relative,d in guard["source_sha256"].items():
            ck(sha(FORMAL/relative)==d,"current protected source "+relative)
        ledger=pd.read_csv(OUT/"all_100_trial_comparison.csv",float_precision="round_trip").sort_values("trial")
        predictions=pd.read_csv(OUT/"all_100_selection_set_predictions.csv",float_precision="round_trip")
        ck(len(ledger)==100 and ledger.trial.tolist()==list(range(100)),"exact100 ledger")
        ck(len(predictions)==45000 and not predictions[["trial","patient_id"]].duplicated().any(),"100x450 unique predictions")
        allp={};scores=[]
        for i,row in enumerate(trials):
            pframe=predictions[predictions.trial==i]
            ck(pframe.patient_id.tolist()==V.patient_id.tolist(),"trial"+str(i)+" stable450 IDs")
            ck(np.array_equal(pframe.y,V.y),"trial"+str(i)+" correct labels")
            p=pframe.probability.to_numpy();allp[i]=p
            ck(p.shape==(450,) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"trial"+str(i)+" probabilities")
            cr,au=credit(V.y,p);ap=average_precision_score(V.y,p);r=ledger.iloc[i]
            ck(int(r.selection_auc_pair_credit_twice)==cr,"trial"+str(i)+" exact concordance")
            close(r.selection_set_roc_auc,au,"trial"+str(i)+" AUC")
            close(r.selection_set_average_precision,ap,"trial"+str(i)+" AP")
            close(r.mean_15fold_cv_auc,row["mean_cv_auc"],"trial"+str(i)+" originalCV")
            ck(json.loads(r.params_json)==row["params"],"trial"+str(i)+" exact frozenparams")
            cp=OUT/"checkpoints"/f"trial_{i:03d}.json";cached=read(cp)
            csv=OUT/"checkpoints"/f"trial_{i:03d}_predictions.csv"
            ck(cached["prediction_sha256"]==sha(csv) and cached["guard_sha256"]==digest,"trial"+str(i)+" cache hashes")
            pc=pd.read_csv(csv,float_precision="round_trip")
            ck(np.array_equal(pc.probability,p),"trial"+str(i)+" cache/matrix agreement")
            scores.append((cr,row["mean_cv_auc"],-i,i,float(au),float(ap)))
        best=max(scores)
        i=best[3];source=trials[i]
        ck(lock["trial"]==i,"correct450 argmax/tie rule")
        ck(ledger.loc[ledger.selected_by_450_auc,"trial"].tolist()==[i],"selection flag exact")
        cvbest=max(trials,key=lambda r:(r["mean_cv_auc"],-r["trial"]))
        ck(cvbest["trial"]==mainlock["best_trial"]==lock["primary_cv_selected_trial"],"primary stays CV-selected")
        ck(ledger.loc[ledger.primary_selected_by_cv,"trial"].tolist()==[mainlock["best_trial"]],"primary referenceflag")
        ck(lock["params"]==source["params"],"selected params equal frozen trial")
        ck(lock["features"]==mainlock["features"] and lock["model_seed"]==mainlock["model_seed"],"features/seed unchanged")
        ck(lock["single_model_only"] and lock["independent_validation"] is False,"single-model and bias role")
        ck("not_independent" in lock["analysis_role"] and "selection_on_same_450" in lock["selection_bias_status"],"explicit exploratory labels")
        with np.load(FORMAL/"analysis/selection/full"/source["predictions_file"]) as npz:
            q=npz["mean_oof"].copy();oo=npz["oof"]
            ck(oo.shape==(3,1072),"source OOF three-repeat shape")
            close(q,oo.mean(0),"source OOF average")
        threshold=youden(D.y,q)
        close(lock["threshold"],threshold,"development-only Youden threshold")
        close(lock["mean_15fold_cv_auc"],np.mean(source["fold_auc"]),"source15foldmean")
        close(lock["development_average_oof_auc"],roc_auc_score(D.y,q),"source development AUC")
        selected=pd.read_csv(OUT/"selected_row_level_predictions.csv",float_precision="round_trip")
        ds=selected.query('split=="development_oof"');vs=selected.query('split=="selection_set_450"')
        ck(ds.patient_id.tolist()==D.patient_id.tolist() and vs.patient_id.tolist()==V.patient_id.tolist(),"selected IDs align")
        ck(np.array_equal(ds.probability,q) and np.array_equal(vs.probability,allp[i]),"selected rows equal originals")
        ck(np.array_equal(selected.prediction,selected.probability>=threshold),"selected thresholded predictions")
        primary_frame=pd.read_csv(FORMAL/"analysis/final/row_level_predictions.csv",float_precision="round_trip").query('split=="validation"')
        ck(primary_frame.patient_id.tolist()==V.patient_id.tolist(),"primary450 order")
        pp=primary_frame.probability.to_numpy();sp=allp[i]
        ck(np.array_equal(allp[mainlock["best_trial"]],pp),"primary candidate bitwise replay")
        # Saved estimators are loaded and predicted only; no fit method is called.
        saved=joblib.load(OUT/"selected_single_model.joblib")
        primary=joblib.load(FORMAL/"analysis/final/locked_model.joblib")
        from xgboost import XGBClassifier,Booster,DMatrix
        ck(isinstance(saved["model"],XGBClassifier),"one XGBClassifier saved")
        ck(saved["features"]==lock["features"] and saved["params"]==lock["params"],"saved model spec")
        ck(saved["model"].get_booster().num_boosted_rounds()==lock["params"]["n_estimators"],"saved boosting rounds")
        h=joblib.hash(saved["preprocessor"])
        ck(h==lock["preprocessor_state_hash"]==joblib.hash(primary["preprocessor"]),"same immutable primary preprocessor")
        Z=saved["preprocessor"].transform(V)[lock["features"]]
        p=saved["model"].predict_proba(Z)[:,1]
        ck(np.array_equal(p,sp),"saved single-model predictions bitwise exact")
        ck(joblib.hash(saved["preprocessor"])==h,"prediction did not mutate preprocessor")
        native=Booster();native.load_model(OUT/"selected_xgboost_model.json")
        ck(np.array_equal(native.predict(DMatrix(Z,feature_names=lock["features"])),sp),"nativeJSON predictions bitwise exact")
        table=pd.read_csv(OUT/"conditional_metrics_comparison.csv",float_precision="round_trip")
        boot={}
        for split,frame,pvec,filename in [
            ("development_oof",D,q,"bootstrap_selected_development_oof.csv"),
            ("selection_set_450",V,sp,"bootstrap_selected_selection_set_450.csv")]:
            bs=pd.read_csv(OUT/filename,float_precision="round_trip")
            ck(len(bs)==1000 and bs.replicate.tolist()==list(range(1,1001)),split+" exact1000 bootstrap")
            recomputed=pd.DataFrame([metrics(frame.y.to_numpy()[ix],pvec[ix],threshold) for ix in draws(frame.patient_key)])
            for key in recomputed:
                close(bs[key],recomputed[key],split+" allbootstrap "+key)
            row=table[(table.model=="validation_selected_exploratory")&(table.split==split)].iloc[0]
            point=metrics(frame.y,pvec,threshold)
            for key,value in point.items():close(row[key],value,split+" point "+key)
            for key in KEYS:
                z=recomputed[key].dropna();ci=z.quantile([.025,.975])
                close([row[key+"_lo"],row[key+"_hi"]],ci,split+" CI "+key)
                ck(row[key+"_bootstrap_valid"]==len(z),split+" validbootstrap "+key)
            ck(row.bootstrap_requested==row.bootstrap_attempted==1000,split+" budgetmetadata")
            ck(row.bootstrap_unit=="frozen_linkage_key_cluster",split+" bootstrapunit")
            ck("not selection-bias-corrected" in row.interval_interpretation,split+" conditionalCIlabel")
            boot[split]=recomputed
        refs=table[table.model=="cv_selected_primary_reference"]
        ck(len(refs)==2 and refs.selection_bias_status.str.contains("development-CV-selected").all(),"primary references correctly labelled")
        paired=pd.read_csv(OUT/"paired_bootstrap_selected_minus_primary.csv",float_precision="round_trip")
        ck(len(paired)==1000 and paired.replicate.tolist()==list(range(1,1001)),"exact1000 paired draws")
        pr=[]
        y=V.y.to_numpy()
        for ix in draws(V.patient_key):
            sa=roc_auc_score(y[ix],sp[ix]);pa=roc_auc_score(y[ix],pp[ix])
            sap=average_precision_score(y[ix],sp[ix]);pap=average_precision_score(y[ix],pp[ix])
            pr.append([sa,pa,sa-pa,sap,pap,sap-pap])
        pair=pd.DataFrame(pr,columns=["selected_auc","primary_auc","auc_difference","selected_ap","primary_ap","ap_difference"])
        for key in pair:close(paired[key],pair[key],"paired replicate "+key)
        close(pair.selected_auc,boot["selection_set_450"].roc_auc,"same bootstrap draws throughout")
        pcs=pd.read_csv(OUT/"paired_comparison_conditional_intervals.csv",float_precision="round_trip")
        for key,column,delta in [
            ("roc_auc","auc_difference",roc_auc_score(y,sp)-roc_auc_score(y,pp)),
            ("average_precision","ap_difference",average_precision_score(y,sp)-average_precision_score(y,pp))]:
            row=pcs[pcs.metric==key].iloc[0]
            close(row.difference_selected_minus_primary,delta,key+" paired point")
            close([row.ci_lower,row.ci_upper],pair[column].quantile([.025,.975]),key+" paired CI")
            ck(row.valid_bootstrap==row.requested_bootstrap==1000,key+" pairedbudget")
            ck("NOT repeated" in row.interval_interpretation and "not a selection-adjusted" in row.interval_interpretation,key+" no false superiority claim")
        progress=read(OUT/"progress.json")
        ck(progress["status"]=="complete" and progress["completed"]==progress["required"]==100 and progress["selected_trial"]==i,"complete progress")
        for path in OUT.glob("*"):
            if path.is_file():hashes[path.name]=sha(path)
        result.update(selected_trial=i,primary_trial=mainlock["best_trial"],selection_set_auc=best[4],
            primary_same450_auc=float(roc_auc_score(y,pp)),selection_set_ap=best[5],
            development_mean_15fold_auc=source["mean_cv_auc"],development_youden=threshold,
            selected_features=lock["features"],max_auc_tied_trials=[s[3] for s in scores if s[0]==best[0]],
            paired_auc_difference=float(roc_auc_score(y,sp)-roc_auc_score(y,pp)),
            paired_auc_ci=pair.auc_difference.quantile([.025,.975]).tolist(),
            predictions_checked=45000,development_bootstrap_recomputed=1000,selection_set_bootstrap_recomputed=1000,paired_bootstrap_recomputed=1000)
    except Exception as e:
        checks.append({"check":"audit exception","passed":False,"error":str(e),"traceback":traceback.format_exc()})
    failed=[c for c in checks if not c["passed"]]
    result.update(status="PASS" if not failed else "FAIL",scope="Read-only independent numerical audit; no model fitting",
        n_checks=len(checks),failures=failed,artifact_sha256=hashes,
        interpretation="Trial selected on same450 records; selected AUC is apparent selection-set performance; fixed-model bootstrap does not correct candidate-selection optimism.")
    report=PROJECT/"qa/audit_completed_exploratory.json";report.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({k:result.get(k) for k in ["status","n_checks","selected_trial","selection_set_auc","primary_same450_auc","paired_auc_difference","paired_auc_ci"]}))
    if failed:print(json.dumps(failed,indent=2))
    raise SystemExit(1 if failed else 0)

if __name__=="__main__":main()
