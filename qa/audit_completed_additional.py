#!/usr/bin/env python3
"""No-fit audit of saved 51-feature SHAP, descriptive top-k, and S3/S4."""
from pathlib import Path
import sys,json,traceback
import numpy as np
import pandas as pd
from scipy.special import expit
import yaml
from audit_completed_exploratory import metrics,draws,youden,sha,read,KEYS

PROJECT=Path(__file__).resolve().parent.parent
FORMAL=PROJECT/"formal"
OUT=FORMAL/"analysis/final"

def main():
    checks=[];details={};hashes={}
    def ck(ok,name):checks.append({"check":name,"passed":bool(ok)})
    def close(a,b,name,tol=1e-12):ck(np.allclose(a,b,atol=tol,rtol=0,equal_nan=True),name)
    try:
        raw=pd.read_csv(FORMAL/"input/cohort_observed.csv")
        D=raw.query('split=="development"').sort_values("patient_id").reset_index(drop=True)
        V=raw.query('split=="validation"').sort_values("patient_id").reset_index(drop=True)
        cfg=yaml.safe_load((FORMAL/"benchmark/original_config.yaml").read_text())
        fs=cfg["lab_features"]+["NLR","LMR","PLR","SII","SIRI","NMR","age_num","sex_male"]
        completed=read(OUT/"additional_complete.json")
        ck(completed["cross_fitted_shap"] and completed["shap_topk_points"]==51 and completed["benchmark_bootstrap"]==1000 and completed["primary_model_changed"] is False,"completion scope")
        ck(completed["code_sha256"]==sha(FORMAL/"code/additional_complete.py"),"additional source unchanged")
        source=pd.read_csv(PROJECT/"ten_model_verified/ten_model_oof.csv",float_precision="round_trip")
        xgb=source.query('algorithm=="XGBoost"').set_index("patient_id").loc[D.patient_id]
        pred=pd.read_csv(OUT/"cross_fitted_shap_predictions.csv",float_precision="round_trip").set_index("patient_id").loc[D.patient_id]
        ck(len(pred)==1072 and pred.index.is_unique,"SHAP prediction IDs")
        ck(np.array_equal(pred.probability,xgb.probability),"SHAP bitwise original benchmark prediction replay")
        ck(np.array_equal(pred.y,D.y) and np.array_equal(pred.outer_fold,xgb.outer_fold),"SHAP prediction labels/folds")
        ck(not set(pred.index)&set(V.patient_id),"SHAP51 excludes450")
        long=pd.read_csv(OUT/"cross_fitted_shap_long.csv",float_precision="round_trip")
        ck(len(long)==1072*51 and not long[["patient_id","feature"]].duplicated().any(),"SHAP54672 unique records")
        ck(set(long.patient_id)==set(D.patient_id) and set(long.feature)==set(fs),"SHAP feature/record coverage")
        counts=long.groupby("patient_id").size();ck((counts==51).all(),"SHAP51 entries perrecord")
        base=long.groupby("patient_id").base_value.agg(["first","nunique"])
        ck((base["nunique"]==1).all(),"SHAPonebaseperrecord")
        sv=long.groupby("patient_id").shap_value.sum().reindex(D.patient_id)
        reconstructed=expit(sv.to_numpy()+base["first"].reindex(D.patient_id).to_numpy())
        error=float(np.max(abs(reconstructed-pred.probability.to_numpy())))
        ck(error<1e-5,"native TreeSHAP probability reconstruction")
        metadata=read(OUT/"cross_fitted_shap_metadata.json")
        ck(metadata["algorithm"]=="XGBoost" and metadata["scale"]=="log_odds" and metadata["method"]=="native TreeSHAP","SHAPmethod andscale")
        ck(metadata["n"]==1072 and metadata["n_features"]==51 and metadata["all_probabilities_replay_completed_benchmark"],"SHAP metadata scope")
        ck(len(metadata["sources"])==5,"five SHAPsources")
        for item in metadata["sources"]:
            i=item["fold"];path=FORMAL/"analysis/benchmark/checkpoints"/f"outer_{i}"/"XGBoost/complete.json"
            checkpoint=read(path)
            ck(item["source_sha256"]==sha(path) and item["params"]==checkpoint["params"],f"SHAPfold{i} owninnerselectedparams")
            ck(item["seed"]==2029+1000*i and item["training_records"]+item["heldout_records"]==1072,f"SHAPfold{i} scope")
            ck(item["max_probability_replay_error"]==0,f"SHAPfold{i} exactreplayrecord")
        rank=pd.read_csv(OUT/"cross_fitted_shap_ranking.csv",float_precision="round_trip")
        actual=long.assign(abs_shap=long.shap_value.abs()).groupby("feature").abs_shap.mean().reindex(fs).rename("mean_abs_shap").reset_index()
        actual["original_order"]=np.arange(len(fs))
        actual=actual.sort_values(["mean_abs_shap","original_order"],ascending=[False,True],kind="stable")
        ck(rank.feature.tolist()==actual.feature.tolist() and rank["rank"].tolist()==list(range(1,52)),"SHAP ranking order/ties")
        close(rank.mean_abs_shap,actual.mean_abs_shap,"SHAPranking magnitudes")
        curve=read(OUT/"shap_topk/curve.json")
        protocol=read(OUT/"shap_topk/protocol.json")
        chosen=read(OUT/"shap_topk_selection.json")
        ck(len(curve)==51 and [r["k"] for r in curve]==list(range(1,52)),"complete51 SHAPtopkpoints")
        ck(protocol["features_in_shap_order"]==rank.feature.tolist() and protocol["primary_model_changed"] is False,"descriptive SHAPordering")
        ck(protocol["params"]==read(FORMAL/"analysis/benchmark/checkpoints/full/XGBoost/complete.json")["params"],"SHAPtopk fixed51parameters")
        ck(protocol["rank_sha256"]==sha(OUT/"cross_fitted_shap_ranking.csv") and protocol["foldcache_sha256"]==sha(FORMAL/"analysis/selection/full/prepared_folds.joblib"),"SHAPtopk inputhash")
        for row in curve:
            k=row["k"];aa=np.asarray(row["fold_auc"])
            ck(len(aa)==5 and row["features"]==rank.feature.tolist()[:k] and row["added"]==rank.feature.tolist()[k-1],f"SHAPtopk{k} inputs")
            close(row["mean_auc"],aa.mean(),f"SHAPtopk{k} mean")
            close(row["sd_auc"],aa.std(ddof=1),f"SHAPtopk{k} SD")
            close(row["se_auc"],aa.std(ddof=1)/np.sqrt(5),f"SHAPtopk{k} SE")
        peak=max(curve,key=lambda r:np.mean(r["fold_auc"]))
        cutoff=np.mean(peak["fold_auc"])-np.std(peak["fold_auc"],ddof=1)/np.sqrt(5)
        minimum=next(r for r in curve if np.mean(r["fold_auc"])>=cutoff-1e-12)
        ck(chosen["peak_k"]==peak["k"] and chosen["one_se_k"]==minimum["k"] and chosen["one_se_features"]==minimum["features"],"SHAPstandardOneSE smallestqualifyingk")
        close(chosen["one_se_cutoff"],cutoff,"SHAPstandardOneSEcutoff")
        ck("does not replace primary" in chosen["role"],"SHAPbranch remainssecondary")
        mainlock=read(FORMAL/"analysis/selection/full/locked_primary.json")
        ck(mainlock==read(OUT/"locked_primary.json"),"mainlock unchanged")
        s3=pd.read_csv(OUT/"Table_S3.csv",float_precision="round_trip")
        s4=pd.read_csv(OUT/"Table_S4.csv",float_precision="round_trip")
        ck(source.algorithm.nunique()==10 and len(s3)==len(s4)==100,"tenmodels tenmetrics S3S4")
        ck(not s3[["algorithm","metric"]].duplicated().any() and not s4[["algorithm","metric"]].duplicated().any(),"S3S4 uniqueness")
        benchmark=[]
        for name,frame in source.groupby("algorithm"):
            ck(len(frame)==1072 and frame.patient_id.is_unique and set(frame.patient_id)==set(D.patient_id),name+" OOFcoverage")
            if "patient_key" not in frame:
                frame=frame.merge(D[["patient_id","patient_key"]],on="patient_id",validate="one_to_one")
            ck(frame.y.eq(frame.patient_id.map(D.set_index("patient_id").y)).all(),name+" labels")
            ck(frame.patient_key.eq(frame.patient_id.map(D.set_index("patient_id").patient_key)).all(),name+" linkagekeys")
            p=frame.probability.to_numpy();y=frame.y.to_numpy();threshold=youden(y,p)
            folded=pd.DataFrame([metrics(g.y,g.probability,threshold) for _,g in frame.groupby("outer_fold")])
            point=metrics(y,p,threshold)
            saved=pd.read_csv(OUT/("bootstrap_benchmark_"+name+".csv"),float_precision="round_trip")
            ck(len(saved)==1000 and saved.replicate.tolist()==list(range(1,1001)),name+" exact1000bootstrap")
            recomputed=pd.DataFrame([metrics(y[ix],p[ix],threshold) for ix in draws(frame.patient_key)])
            for key in recomputed:
                close(saved[key],recomputed[key],name+" bootstrapall "+key)
            for key in KEYS:
                a=s3[(s3.algorithm==name)&(s3.metric==key)].iloc[0]
                b=s4[(s4.algorithm==name)&(s4.metric==key)].iloc[0]
                close([a["mean"],a.sd,a.se],[folded[key].mean(),folded[key].std(ddof=1),folded[key].std(ddof=1)/np.sqrt(5)],name+" S3 "+key)
                close(b.estimate,point[key],name+" S4point "+key)
                close([b.ci_lower,b.ci_upper],recomputed[key].dropna().quantile([.025,.975]),name+" S4CI "+key)
                ck(b.valid_bootstrap==recomputed[key].notna().sum(),name+" validbootstrap "+key)
                close([a.threshold_pooled,b.threshold_pooled],[threshold,threshold],name+" threshold "+key)
            benchmark.append({"algorithm":name,"mean_fold_auc":float(folded.roc_auc.mean()),"pooled_oof_auc":point["roc_auc"],"bootstrap_recomputed":1000})
        for name in ["cross_fitted_shap_long.csv","cross_fitted_shap_predictions.csv","cross_fitted_shap_ranking.csv","cross_fitted_shap_metadata.json","shap_topk_curve.csv","shap_topk_selection.json","Table_S3.csv","Table_S4.csv"]:
            hashes[name]=sha(OUT/name)
        details.update(shap_rows=len(long),shap_features=51,shap_probability_reconstruction_max_abs_error=error,
            shap_topk_points=51,shap_topk_peak_k=peak["k"],shap_topk_one_se_k=minimum["k"],shap_topk_cutoff=float(cutoff),
            shap_topk_selected_features=minimum["features"],primary_greedy_selected_features=mainlock["features"],
            source_prediction_bitwise_equal=True,total_tenmodel_bootstrap_recomputed=10000,tenmodel_statistics=benchmark)
    except Exception as e:
        checks.append({"check":"auditexception","passed":False,"error":str(e),"traceback":traceback.format_exc()})
    failed=[r for r in checks if not r["passed"]]
    details.update(status="PASS" if not failed else "FAIL",scope="Read-only additional outputs audit; no model fitting",n_checks=len(checks),failures=failed,artifact_sha256=hashes,
        interpretation="SHAP Top-k is a separate descriptive postranking comparison. S3 uses fivefold means; S4 pooledOOF conditional bootstrap. Global familyselection remains conditional.")
    report=PROJECT/"qa/audit_completed_additional.json";report.write_text(json.dumps(details,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({k:details.get(k) for k in ["status","n_checks","shap_topk_peak_k","shap_topk_one_se_k","shap_probability_reconstruction_max_abs_error","total_tenmodel_bootstrap_recomputed"]}))
    if failed:print(json.dumps(failed,indent=2))
    raise SystemExit(1 if failed else 0)

if __name__=="__main__":main()
