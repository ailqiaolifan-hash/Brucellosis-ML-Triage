#!/usr/bin/env python3
"""Export verified outer-OOF results from completed checkpoints, without fitting."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parents[2]
MODELS=['AdaBoost','DecisionTree','GradientBoosting','KNN','LightGBM','LogisticRegression','MLP','NaiveBayes','RandomForest','XGBoost']
def main():
 p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=ROOT);a=p.parse_args();root=a.project
 source=root/'formal/analysis/benchmark';raw=pd.read_csv(root/'formal/input/cohort_observed.csv',dtype={'patient_id':str,'patient_key':str});d=raw[raw.split=='development'].set_index('patient_id');v=raw[raw.split=='validation'];folds=pd.read_csv(root/'formal/input/frozen_outer_folds.csv',dtype={'patient_id':str}).set_index('patient_id');oof=[];frows=[];rrows=[]
 assert len(raw)==1522 and raw.patient_id.is_unique and len(d)==1072 and len(v)==450
 assert not set(d.patient_key)&set(v.patient_key) and set(folds.index)==set(d.index)
 assert np.array_equal(d.y.to_numpy(),(d.group=='B').astype(int).to_numpy())
 status=json.loads((source/'status.json').read_text());assert status['full_feature_contexts_complete']==status['full_feature_contexts_required']==60 and status['grid_evaluated']==status['grid_required'] and status['optuna_finished']==status['optuna_required']
 for name in MODELS:
  rows=[];parts=[]
  for i in range(1,6):
   j=json.loads((source/'checkpoints'/f'outer_{i}'/name/'complete.json').read_text());q=pd.DataFrame({'algorithm':name,'outer_fold':i,'patient_id':j['patient_id'],'y':j['y'],'probability':j['probability']});q.patient_id=q.patient_id.astype(str);expected=folds[folds.outer_fold==i].index
   assert q.patient_id.is_unique and set(q.patient_id)==set(expected) and np.array_equal(q.y,d.loc[q.patient_id,'y'])
   assert not set(d.loc[expected,'patient_key'])&set(d.drop(expected).patient_key)
   assert q.probability.between(0,1).all();auc=roc_auc_score(q.y,q.probability);ap=average_precision_score(q.y,q.probability)
   assert np.isclose(auc,j['outer_roc_auc'],rtol=0,atol=1e-12) and np.isclose(ap,j['outer_pr_auc'],rtol=0,atol=1e-12)
   rows.append(dict(algorithm=name,outer_fold=i,n=len(q),cases=int(q.y.sum()),controls=int((1-q.y).sum()),roc_auc=auc,average_precision=ap,mean_inner_auc=j['mean_auc'],selected_stage=j['stage'],selected_trial=j.get('trial'),convergence_warnings_outer=j.get('convergence_warnings_outer',0)));parts.append(q)
  q=pd.concat(parts,ignore_index=True);assert q.patient_id.is_unique and set(q.patient_id)==set(d.index);x=pd.DataFrame(rows);aa=x.roc_auc;bb=x.average_precision
  r=dict(algorithm=name,n_folds=5,n_oof=len(q),mean_outer_roc_auc=aa.mean(),sd_outer_roc_auc=aa.std(ddof=1),se_outer_roc_auc=aa.std(ddof=1)/np.sqrt(5),pooled_oof_roc_auc=roc_auc_score(q.y,q.probability),mean_outer_ap=bb.mean(),sd_outer_ap=bb.std(ddof=1),se_outer_ap=bb.std(ddof=1)/np.sqrt(5),pooled_oof_ap=average_precision_score(q.y,q.probability));r.update({f'fold_{i+1}_roc_auc':x for i,x in enumerate(aa)});rrows.append(r);frows.extend(rows);oof.append(q)
 ranking=pd.DataFrame(rrows).sort_values('mean_outer_roc_auc',ascending=False,kind='stable').reset_index(drop=True);ranking.insert(0,'rank',np.arange(1,len(ranking)+1));out=root/'ten_model_verified';out.mkdir(exist_ok=True)
 ranking.to_csv(out/'ranking.csv',index=False,float_format='%.17g');pd.DataFrame(frows).to_csv(out/'fold_metrics.csv',index=False,float_format='%.17g');pd.concat(oof,ignore_index=True).to_csv(out/'ten_model_oof.csv',index=False,float_format='%.17g');(out/'audit.json').write_text(json.dumps({'status':'PASS','scope':'outer-OOF alignment, locked fold membership, grouped separation, complete search status, recomputed AUC and AP; not the original expanded archive audit','winner_by_mean_outer_auc':ranking.iloc[0].algorithm,'algorithms':10,'outer_prediction_rows':len(d)*10},indent=2)+'\n');print('Verified 10-model outer OOF export complete.')
if __name__=='__main__':main()
