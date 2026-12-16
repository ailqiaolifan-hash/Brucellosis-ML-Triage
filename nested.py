from develop import *
# Audit only: reselect and retune from scratch without each outer fold.
def run(i):
 tr,va=sp[i];h=d.iloc[tr].reset_index(drop=True);ss=sum([folds(h,k) for k in seeds],[])
 stem='nested/fold'+str(i+1)
 foldtable(h,ss).to_csv(stem+'_ids.csv',index=False)
 data=cv(h,ss,F);ff=[];path=[]
 for k in range(7):
  scores=[]
  for j,f in enumerate(F):
   if j not in ff:
    a=evaluate('LGB',fixed['LGB'],data[:5],ff+[j])
    scores.append((np.mean(a),j,a))
  mean,j,arr=max(scores,key=lambda t:t[0]);ff.append(j)
  path.append(dict(k=k+1,added=F[j],mean=mean,se=np.std(arr,ddof=1)/np.sqrt(5),scores=json.dumps(arr)))
 v=pd.DataFrame(path);v.to_csv(stem+'_path.csv',index=False)
 feat=7
 selected=[F[j] for j in ff[:feat]]
 print(i,selected,flush=True)
 best=tune('LGB',cv(h,ss,selected),100,31415,stem+'_trials.csv',True)
 p=json.loads(best['params']);z=predict('LGB',p,*prep(h,d.iloc[va],selected))
 return dict(fold=i+1,k=feat,selected='|'.join(selected),trial=best['trial'],inner=best['mean'],outer=auc(y[va],z),AP=ap(y[va],z)),z
if __name__=='__main__':
 out=d[['research_id','Y']].copy();rows=[]
 with ProcessPoolExecutor(5) as ex:
  for i,(r,z) in enumerate(ex.map(run,range(5))):rows.append(r);out.loc[sp[i][1],'prob']=z
 out.to_csv('nested/oof.csv',index=False);v=pd.DataFrame(rows);v.to_csv('nested/summary.csv',index=False)
 print(v, v.outer.mean(),auc(y,out.prob))
