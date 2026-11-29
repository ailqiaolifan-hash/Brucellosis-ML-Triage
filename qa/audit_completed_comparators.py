#!/usr/bin/env python3
"""Read-only comparator/ablation audit. Saved models may predict; none is fitted."""
from pathlib import Path
import sys,json,traceback
import numpy as np
import pandas as pd
import joblib
import yaml
from sklearn.metrics import roc_auc_score
from audit_completed_exploratory import metrics,draws,youden,sha,read,KEYS

PROJECT=Path(__file__).resolve().parent.parent
FORMAL=PROJECT/"formal"
OUT=FORMAL/"analysis/final"
sys.path.insert(0,str(FORMAL/"benchmark"))

def main():
    checks=[];details={};hashes={}
    def ck(ok,name):checks.append({"check":name,"passed":bool(ok)})
    def close(a,b,name,tol=1e-12):ck(np.allclose(a,b,atol=tol,rtol=0,equal_nan=True),name)
    marker=OUT/"comparators_complete.json"
    if not marker.exists():
        print(json.dumps({"status":"INCOMPLETE","reason":"comparators_complete.json not yet present"}))
        raise SystemExit(2)
    try:
        state=read(marker);lock=read(OUT/"locked_primary.json")
        ck(state["baselines"]==7 and state["ablations"]==len(lock["features"])==8,"seven baselines eight ablations")
        ck(state["bootstrap_iterations"]==1000 and not state["validation_used_for_parameter_selection"],"bootstrap/selection scope")
        ck(state["code_sha256"]==sha(FORMAL/"code/comparators_complete.py"),"comparator code unchanged")
        data=pd.read_csv(FORMAL/"input/cohort_observed.csv")
        D=data.query('split=="development"').sort_values("patient_id").reset_index(drop=True)
        V=data.query('split=="validation"').sort_values("patient_id").reset_index(drop=True)
        cfg=yaml.safe_load((FORMAL/"benchmark/original_config.yaml").read_text())
        labs=cfg["lab_features"];FS=labs+["NLR","LMR","PLR","SII","SIRI","NMR","age_num","sex_male"]
        selected=lock["features"]
        def complete(frame):
            n,l,m,p=[frame[c] for c in ["NEUT#","LYMPH#","MONO#","PLT"]]
            ratio=pd.DataFrame({"NLR":n/l.where(l>0),"LMR":l/m.where(m>0),"PLR":p/l.where(l>0),"SII":p*n/l.where(l>0),"SIRI":n*m/l.where(l>0),"NMR":n/m.where(m>0)})
            return frame[labs].notna().all(1)&np.isfinite(ratio).all(1)
        CD=D[complete(D)].reset_index(drop=True);CV=V[complete(V)].reset_index(drop=True)
        ck(len(D)==1072 and len(V)==450 and len(CD)==843 and len(CV)==357,"frozen andcompletecase counts")
        primary_rows=pd.read_csv(OUT/"row_level_predictions.csv",float_precision="round_trip").query('split=="validation"').set_index("patient_id")
        primary_prob=primary_rows.loc[V.patient_id].probability.to_numpy()
        primary_bundle=joblib.load(OUT/"locked_model.joblib")
        inner=pd.read_csv(FORMAL/"input/source_inner_fold_assignments.csv").query('context=="full"').set_index("patient_id").inner_fold
        repeated=pd.read_csv(FORMAL/"input/source_repeat_fold_assignments.csv")
        def fold_specs(frame):
            result=[];coverage=np.zeros((3,len(frame)),int)
            for r in range(1,4):
                mapping=inner if r==1 else repeated[repeated["repeat"]==r].set_index("patient_id").fold
                ids=frame.patient_id.map(mapping);ck(ids.notna().all(),"foldmapping coverage")
                for j in range(1,6):
                    tr=np.flatnonzero(ids!=j);va=np.flatnonzero(ids==j);coverage[r-1,va]+=1
                    ck(not set(frame.iloc[tr].patient_key)&set(frame.iloc[va].patient_key),"foldkey separation")
                    ck(frame.iloc[tr].y.nunique()==frame.iloc[va].y.nunique()==2,"foldbothclass support")
                    result.append((r-1,va))
            ck((coverage==1).all(),"onceperrepeat OOF coverage")
            return result
        folds={"normal":fold_specs(D),"complete":fold_specs(CD)}
        specs=[
            ("age_sex",["age_num","sex_male"],False),
            ("selected_lab_only",[f for f in selected if f not in ["age_num","sex_male"]],False),
            ("selected_no_sex",[f for f in selected if f!="sex_male"],False),
            ("selected_no_age",[f for f in selected if f!="age_num"],False),
            ("all51",FS,False),("all_labs_no_demographics",FS[:-2],False),
            ("complete_case_retrain",selected,True)]
        aggregate=pd.read_csv(OUT/"baseline_metrics.csv",float_precision="round_trip").set_index("model")
        aggregate_ab=pd.read_csv(OUT/"ablation_metrics.csv",float_precision="round_trip").set_index("removed")
        ck(set(aggregate.index)=={s[0] for s in specs},"baseline aggregate coverage")
        ck(set(aggregate_ab.index)==set(selected),"ablation aggregate coverage")
        excluded={"Control subgroup","Clinical diagnosis","ICD-10","Clinical department","Care setting","y","group","split","patient_id","patient_key"}
        records=[]
        def audit_model(name,folder,dd,vv,features,spec,metric,aggregate_row,pairfile):
            pred=pd.read_csv(folder/"validation_predictions.csv",float_precision="round_trip")
            oof=pd.read_csv(folder/"development_oof.csv",float_precision="round_trip")
            ck(pred.patient_id.tolist()==vv.patient_id.tolist() and oof.patient_id.tolist()==dd.patient_id.tolist(),name+" stable ID alignment")
            ck(np.array_equal(pred.y,vv.y) and np.array_equal(oof.y,dd.y),name+" label alignment")
            ck(not set(pred.patient_id)&set(oof.patient_id),name+" development/validation separation")
            p=pred.probability.to_numpy();q=oof.probability.to_numpy();threshold=youden(dd.y,q)
            close(spec["threshold"],threshold,name+" OOFYouden")
            close(pred.threshold,threshold,name+" validationlockedthreshold")
            close(oof.threshold,threshold,name+" OOFthreshold")
            point=metrics(vv.y,p,threshold)
            for key,value in point.items():
                close(metric[key],value,name+" point "+key)
                close(aggregate_row[key],value,name+" aggregatepoint "+key)
            ck(spec["features"]==features and set(features)<=set(FS) and not(set(features)&excluded),name+" exactfeatures andmetadata exclusion")
            bundle=joblib.load(folder/"model.joblib")
            ck(bundle["features"]==features and bundle["params"]==spec["params"] and bundle["threshold"]==threshold,name+" savedmodel specification")
            actual_params=bundle["model"].get_params()
            for key,value in spec["params"].items():
                ck(actual_params[key]==value,name+" estimator actual parameter "+key)
            ck(actual_params["random_state"]==spec["model_seed"] and actual_params["n_jobs"]==1,name+" estimator seed/threads")
            ck(bundle["model"].get_booster().feature_names==features,name+" classifier feature names")
            prep=bundle["preprocessor"];before=joblib.hash(prep)
            z=prep.transform(vv)[features]
            replay=bundle["model"].predict_proba(z)[:,1]
            ck(np.array_equal(replay,p),name+" savedmodel bitwise predict")
            ck(joblib.hash(prep)==before,name+" preprocessor notmutated")
            if name=="age_sex":
                ck(prep.scope=="demographic" and not hasattr(prep,"imputer"),name+" no labimputation input")
            elif name=="complete_case_retrain":
                ck(type(prep).__name__=="CompletePrep" and not hasattr(prep,"imputer"),name+" no completecase imputation")
            else:
                ck(prep.labs==labs and prep.imputer._fit_X.shape==(len(dd),43),name+" only43 labdonors")
            done=read(folder/"complete.json")
            ck(done["model_sha256"]==sha(folder/"model.joblib") and done["predictions_sha256"]==sha(folder/"validation_predictions.csv"),name+" completion hashes")
            ck(done["code_sha256"]==sha(FORMAL/"code/comparators_complete.py"),name+" codehash")
            for relative,digest in done["parent_guard"].items():
                ck(sha(FORMAL/relative)==digest,name+" parentguard "+relative)
            boot=pd.read_csv(folder/"bootstrap_validation.csv",float_precision="round_trip")
            ck(len(boot)==1000 and boot.replicate.tolist()==list(range(1,1001)),name+" 1000bootstrap")
            bs=pd.DataFrame([metrics(vv.y.to_numpy()[ix],p[ix],threshold) for ix in draws(vv.patient_key)])
            for key in bs:close(boot[key],bs[key],name+" independentbootstrap "+key)
            for key in KEYS:
                ci=bs[key].dropna().quantile([.025,.975])
                close([metric[key+"_lo"],metric[key+"_hi"]],ci,name+" CI "+key)
                close([aggregate_row[key+"_lo"],aggregate_row[key+"_hi"]],ci,name+" aggregateCI "+key)
                ck(metric[key+"_bootstrap_valid"]==bs[key].notna().sum(),name+" validCIcount "+key)
            mainp=primary_rows.loc[vv.patient_id].probability.to_numpy()
            pair=read(folder/"paired_auc.json")
            actual_difference=roc_auc_score(vv.y,p)-roc_auc_score(vv.y,mainp)
            close(pair["auc_difference"],actual_difference,name+" paired point sign")
            paired=[]
            yy=vv.y.to_numpy()
            for ix in draws(vv.patient_key):
                paired.append(roc_auc_score(yy[ix],p[ix])-roc_auc_score(yy[ix],mainp[ix]) if len(np.unique(yy[ix]))==2 else np.nan)
            saved_pair=pd.read_csv(folder/pairfile,float_precision="round_trip")
            ck(len(saved_pair)==1000,name+" 1000paired draws")
            close(saved_pair.difference,paired,name+" independentpairedreplicates")
            close([pair["ci_lower"],pair["ci_upper"]],pd.Series(paired).dropna().quantile([.025,.975]),name+" pairedCI")
            ck(pair["difference_direction"]=="comparator_or_ablation_minus_primary_on_identical_records",name+" explicitdirection")
            hashes[str(folder.relative_to(OUT))+"/model.joblib"]=sha(folder/"model.joblib")
            return {"name":name,"validation_n":len(vv),"roc_auc":point["roc_auc"],"threshold":threshold,
                    "paired_auc_difference":actual_difference,"paired_ci":[pair["ci_lower"],pair["ci_upper"]],
                    "saved_model_bitwise_replay":True,"validation_bootstrap_recomputed":1000,"paired_bootstrap_recomputed":1000},q
        for name,features,cc in specs:
            folder=OUT/"comparators"/name
            dd,vv=(CD,CV) if cc else (D,V)
            trial=read(folder/"trials.json");protocol=read(folder/"protocol.json")
            spec=read(folder/"model_spec.json");metric=read(folder/"metrics.json")
            ck(len(trial)==30 and [r["trial"] for r in trial]==list(range(30)),name+" exact30 trials")
            ck(protocol["budget"]==30 and protocol["sampler_trials"]==26 and len(protocol["anchors"])==4 and not protocol["validation_used"],name+" baselineprotocol")
            ff=folds["complete" if cc else "normal"]
            maximum_error=0.
            for row in trial:
                i=row["trial"]
                with np.load(folder/row["predictions_file"]) as npz:
                    oo=npz["oof"];mean=npz["mean_oof"]
                    ck(oo.shape==(3,len(dd)) and np.isfinite(oo).all() and ((oo>=0)&(oo<=1)).all(),name+f" trial{i} OOFarray")
                    close(mean,oo.mean(0),name+f" trial{i} repeatedOOFmean")
                    auc=[roc_auc_score(dd.y.to_numpy()[va],oo[r,va]) for r,va in ff]
                    close(row["fold_auc"],auc,name+f" trial{i} all15 AUC")
                    close(row["mean_auc"],np.mean(auc),name+f" trial{i} meanCV")
                    maximum_error=max(maximum_error,float(np.max(abs(np.asarray(auc)-row["fold_auc"]))))
                if i<4:ck(row["params"]==protocol["anchors"][i],name+f" trial{i} exactanchor")
            best=max(trial,key=lambda r:np.mean(r["fold_auc"]))
            ck(spec["selected_trial"]==best["trial"] and spec["params"]==best["params"],name+" correct CVargmax")
            close(spec["mean_15fold_auc"],best["mean_auc"],name+" selectedCVmean")
            rec,q=audit_model(name,folder,dd,vv,features,spec,metric,aggregate.loc[name],"bootstrap_paired_"+name+".csv")
            with np.load(folder/best["predictions_file"]) as npz:close(q,npz["mean_oof"],name+" selectedOOF originaltrial")
            devmetric=read(folder/"development_metrics.json")
            for key,value in metrics(dd.y,q,spec["threshold"]).items():close(devmetric[key],value,name+" developmentpoint "+key)
            rec.update(selected_cv_trial=best["trial"],trials=30,max_fold_auc_recompute_error=maximum_error)
            records.append(rec)
        for removed in selected:
            name="drop_"+removed;safe=removed.replace("/","_");folder=OUT/"ablations"/safe
            features=[f for f in selected if f!=removed]
            spec=read(folder/"model_spec.json");metric=read(folder/"metrics.json")
            ck(spec["params"]==lock["params"] and spec["retuned"] is False and spec["imputation_panel_unchanged"],name+" fixedparameters donorpanel")
            ck(len(spec["fold_auc"])==15,name+" fifteenfoldscores recorded")
            close(metric["mean_cv_auc"],np.mean(spec["fold_auc"]),name+" recordedmeanCV")
            rec,q=audit_model(name,folder,D,V,features,spec,metric,aggregate_ab.loc[removed],"bootstrap_paired_"+safe+".csv")
            bundle=joblib.load(folder/"model.joblib")
            ck(joblib.hash(bundle["preprocessor"])==joblib.hash(primary_bundle["preprocessor"]),name+" exactlysame imputationpanel")
            records.append(rec)
        fixed=pd.read_csv(OUT/"complete_case_fixed_predictions.csv",float_precision="round_trip")
        cccombined=pd.read_csv(OUT/"complete_case_predictions.csv",float_precision="round_trip")
        ccm=pd.read_csv(OUT/"complete_case_metrics.csv",float_precision="round_trip")
        ck(fixed.patient_id.tolist()==CV.patient_id.tolist(),"fixed completecase subset IDs")
        ck(np.array_equal(fixed.probability,primary_rows.loc[CV.patient_id].probability),"fixed completecase sameprimary scores")
        expected_models={"same_locked_model_complete_subset","complete_case_retrain"}
        ck(set(ccm.model)==expected_models and set(cccombined.model)==expected_models,"both completecase models covered")
        for name,g in cccombined.groupby("model"):
            ck(g.patient_id.tolist()==CV.patient_id.tolist() and len(g)==357,name+" identical357 comparison")
            row=ccm[ccm.model==name].iloc[0]
            for key,value in metrics(g.y,g.probability,g.threshold.to_numpy()).items():close(row[key],value,name+" completecase combinedpoint "+key)
        details.update(models=records,baseline_count=7,ablation_count=8,baseline_trials_recomputed=210,
            baseline_fold_aucs_recomputed=3150,validation_bootstrap_recomputed=15000,paired_bootstrap_recomputed=15000,
            complete_case_development_n=843,complete_case_validation_n=357)
    except Exception as e:
        checks.append({"check":"auditexception","passed":False,"error":str(e),"traceback":traceback.format_exc()})
    failed=[r for r in checks if not r["passed"]]
    details.update(status="PASS" if not failed else "FAIL",scope="Independent read-only saved-output audit; prediction replay only, no training",n_checks=len(checks),failures=failed,artifact_sha256=hashes,
        limitations=["Ablations retain averaged OOF and15foldAUC summaries but not each repeat's probabilities; perrepeat AUCs cannot be independently recalculated without refitting. Recordedmean,averagedOOFthreshold and all validation metrics/pairedintervals checked.",
                     "Ablation removes classifier inputs only; historical43lab imputation donorpanel unchanged.",
                     "Bootstrap conditions onselectedmodels anddoesnotadjustselectionoptimism; linkagekeys not assertedverifieduniqueindividuals."])
    report=PROJECT/"qa/audit_completed_comparators.json";report.write_text(json.dumps(details,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({k:details.get(k) for k in ["status","n_checks","baseline_count","ablation_count","baseline_fold_aucs_recomputed","validation_bootstrap_recomputed","paired_bootstrap_recomputed"]}))
    if failed:print(json.dumps(failed,indent=2))
    raise SystemExit(1 if failed else 0)

if __name__=="__main__":main()
