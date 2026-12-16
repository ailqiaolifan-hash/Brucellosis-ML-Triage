from common import *
alg='LR NB DT KNN RF Ada GB LGB XGB MLP'.split()
def tune(a,data,n,seed,file,wide=False):
 st=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed))
 rows=[]
 for i in range(n):
  tr=st.ask();p=space(tr,a,wide)
  with warnings.catch_warnings(record=True) as w:
   scores=evaluate(a,p,data)
  st.tell(tr,np.mean(scores))
  rows.append(dict(trial=i,seed=seed,mean=np.mean(scores),sd=np.std(scores,ddof=1),warnings=len(w),params=json.dumps(p),**{'auc'+str(j+1):s for j,s in enumerate(scores)}))
 pd.DataFrame(rows).to_csv(file,index=False)
 return max(rows,key=lambda x:x['mean'])
def job(task):
 a,i=task;sc=a in ['LR','KNN','MLP'];seed=42+i*100+alg.index(a)
 if i:
  tr,va=sp[i-1];df=d.iloc[tr].reset_index(drop=True);splits=folds(df,1000+i)
 else:df=d;splits=sp[:5]
 best=tune(a,cv(df,splits,F,sc),40,seed,f'benchmark/{a}_{i}.csv')
 if i:
  pred=predict(a,json.loads(best['params']),*prep(df,d.iloc[va],F,sc))
  best.update(outer_auc=auc(y[va],pred),outer_ap=ap(y[va],pred))
 else:pred=None
 print(a,i,flush=True)
 return dict(algorithm=a,outer=i,**best),pred
if __name__=='__main__':
 for i,(tr,va) in enumerate(sp[:5],1):foldtable(d.iloc[tr].reset_index(drop=True),folds(d.iloc[tr],1000+i)).to_csv(f'benchmark/inner{i}.csv',index=False)
 out=d[['research_id','Y']].copy();rows=[]
 with ProcessPoolExecutor(7) as ex:
  for row,p in ex.map(job,[(a,i) for a in ['RF','MLP','Ada','GB','XGB','LGB','KNN','DT','LR','NB'] for i in range(6)]):
   rows.append(row)
   if p is not None:out.loc[sp[row['outer']-1][1],row['algorithm']]=p
 out.to_csv('benchmark/outer_predictions.csv',index=False)
 v=pd.DataFrame(rows);v.to_csv('benchmark/best.csv',index=False)
 summary=[]
 for a in alg:
  z=v[v.algorithm==a]
  summary.append(dict(algorithm=a,outer_mean=z.outer_auc.mean(),outer_sd=z.outer_auc.std(),pooled_auc=auc(y,out[a]),pooled_ap=ap(y,out[a]),single_best=z.iloc[0]['mean']))
 u=pd.DataFrame(summary).sort_values('outer_mean',ascending=False);u.to_csv('benchmark/ranking.csv',index=False);print(u)
