from benchmark import *
def platt(prob,yy):
 X=np.c_[np.ones(len(prob)),logit(np.clip(prob,1e-7,1-1e-7))]
 fit=root(lambda w:X.T@(expit(X@w)-yy),[0,1])
 assert np.max(abs(fit.fun))<1e-5
 return fit.x
def apply(prob,ab):return expit(ab[0]+ab[1]*logit(np.clip(prob,1e-7,1-1e-7)))
def train(item):
 name,ff=item
 data=cv(d,sp,ff);fx=evaluate('LGB',fixed['LGB'],data)
 best=tune('LGB',data,100,31415,'tuning/'+name+'.csv',True)
 p=json.loads(best['params']);o=np.zeros((len(d),3));c=o.copy();pars=[];inner=[]
 for i,(tr,va) in enumerate(sp):
  x,u,z,b=data[i];v=predict('LGB',p,x,u,z);o[va,i//5]=v
  assert abs(auc(b,v)-best['auc'+str(i+1)])<1e-11
  h=d.iloc[tr].reset_index(drop=True);q=np.zeros(len(h));k=q.copy()
  for j,(a,r) in enumerate(folds(h,5001+i)):
   q[r]=predict('LGB',p,*prep(h.iloc[a],h.iloc[r],ff));k[r]=j+1
  ab=platt(q,u);c[va,i//5]=apply(v,ab);pars.append(ab.tolist())
  inner.append(pd.DataFrame(dict(outer=i+1,inner=k,dev_index=tr,raw=q)))
 pd.concat(inner).to_csv('tuning/'+name+'_platt_inner.csv',index=False)
 r=o.mean(1);s=c.mean(1);use=np.mean((s-y)**2)<np.mean((r-y)**2);prob=s if use else r
 fpr,tpr,th=roc_curve(y,prob,drop_intermediate=False);cut=th[np.argmax(tpr-fpr)]
 frame=d[['research_id','Y']].copy()
 for j in range(3):frame['raw'+str(j+1)]=o[:,j];frame['platt'+str(j+1)]=c[:,j]
 frame['raw']=r;frame['platt']=s;frame['prob']=prob;frame['pred']=(prob>=cut).astype(int);frame.to_csv('predictions/'+name+'_oof.csv',index=False)
 xx,_,_=prep(d,d,ff)
 m=model('LGB',p).fit(xx,y);m.booster_.save_model('models/'+name+'.txt')
 res=dict(name=name,features=ff,fixed5=np.mean(fx[:5]),fixed15=np.mean(fx),best15=best['mean'],trial=best['trial'],OOF=auc(y,prob),raw_Brier=np.mean((r-y)**2),platt_Brier=np.mean((s-y)**2),use_platt=use,cut=cut)
 dump(dict(**res,params=p,ab=platt(r,y).tolist(),inner_ab=pars,fixed_scores=fx),'models/'+name+'.json')
 print(res,flush=True);return res
if __name__=='__main__':
 assert len(d)==896 and d.Y.sum()==224 and d.research_id.is_unique
 path=pd.read_csv('selection/44.csv');ff=path.iloc[6].features.split('|')
 assert ff==['Age','GGT','SII','EO%','Sex','NEUT#','MicroR']
 assert path[path['pass']].iloc[0].k==6
 sets={'seven':ff,'six':ff[:6]}
 foldtable(d,sp).to_csv('models/folds.csv',index=False)
 pd.DataFrame([fill(d.iloc[i]) for i,j in sp]).to_csv('models/medians.csv',index=False)
 dump(dict(folds=seeds,model_seed=42,fixed=fixed['LGB'],TPE=31415,features=sets,fill=fill(d).to_dict(),focus='seven',oneSE='six',calibration='lower crossfit Brier',threshold='max Youden highest threshold in ties'),'models/design.json')
 with ProcessPoolExecutor(2) as ex:rows=list(ex.map(train,sets.items()))
 pd.DataFrame(rows).to_csv('tuning/summary.csv',index=False)
 for n in sets:
  z=pd.read_csv('tuning/'+n+'.csv');a=load('models/'+n+'.json')
  assert z.shape[0]==100 and np.allclose(z.filter(regex='^auc').mean(axis=1),z['mean']) and z['mean'].idxmax()==a['trial']
  assert abs(a['fixed5']-path.iloc[len(sets[n])-1]['mean'])<1e-10
 files=list(Path('models').glob('*'))+list(Path('predictions').glob('*oof.csv'))+list(Path('tuning').glob('*.csv'))
 dump({str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'Analysis_Lock.json')
