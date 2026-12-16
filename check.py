import pandas as pd, numpy as np,json
from sklearn.metrics import confusion_matrix, roc_auc_score,average_precision_score
p=pd.read_csv('metrics/performance.csv')
rows=[]
for name in ['six','seven']:
 v=pd.read_csv('predictions/'+name+'_test.csv',float_precision='round_trip')
 a=p[(p.name==name)&(p.split=='test')].set_index('metric').value
 assert np.isclose(roc_auc_score(v.Y,v.prob),a.AUC) and np.isclose(average_precision_score(v.Y,v.prob),a.AP)
 for source in ['six','seven']:
  cut=json.load(open('models/'+source+'.json'))['cut']
  tn,fp,fn,tp=confusion_matrix(v.Y,v.prob>=cut).ravel()
  if name==source:
   assert (v.pred==(v.prob>=cut)).all() and np.allclose([tn,fp,fn,tp],[a.TN,a.FP,a.FN,a.TP])
  rows.append(dict(model=name,threshold_source=source,locked=name==source,cut=cut,TP=tp,FP=fp,TN=tn,FN=fn,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp)))
u=pd.DataFrame(rows);print(u.to_string(index=False));u.to_csv('metrics/threshold_diagnostic.csv',index=False)
