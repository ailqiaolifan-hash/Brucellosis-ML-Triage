from common import *
from sklearn.metrics import precision_recall_curve
def weights(y):
 rng=np.random.default_rng(20261214)
 return np.vstack([np.ones(len(y))]+[np.bincount(rng.integers(0,len(y),len(y)),minlength=len(y)) for _ in range(1000)])
def ci(a):return [a[0],*np.nanquantile(a[1:],[.025,.975])]
def div(a,b):return a/np.where(b==0,np.nan,b)
def disc(y,p,w):
 idx=np.argsort(-p);k=np.r_[0,np.where(np.diff(p[idx])!=0)[0]+1]
 pos=np.add.reduceat(w[:,idx]*y[idx],k,axis=1);neg=np.add.reduceat(w[:,idx]*(1-y[idx]),k,axis=1)
 a=pos.cumsum(1);b=neg.cumsum(1)
 au=((a-.5*pos)*neg).sum(1)/(a[:,-1]*b[:,-1]);pr=(np.nan_to_num(div(a,a+b))*pos).sum(1)/a[:,-1]
 assert abs(au[0]-auc(y,p))<1e-12 and abs(pr[0]-ap(y,p))<1e-12
 return au,pr
def metrics(y,p,z,w,nm,tag):
 au,pr=disc(y,p,w);tp=w@(y*z);fp=w@((1-y)*z);fn=w@(y*(1-z));tn=w@((1-y)*(1-z));n=len(y)
 l=logit(p.clip(1e-7,1-1e-7));a=np.zeros(len(w));b=a+1;r=a.copy()
 for _ in range(14):
  q=expit(a[:,None]+b[:,None]*l);g=w*(y-q);h=w*q*(1-q)
  u=g.sum(1);v=g@l;A=h.sum(1);B=h@l;C=h@(l*l);det=A*C-B*B
  a+=(u*C-v*B)/det;b+=(v*A-u*B)/det
  t=expit(r[:,None]+l);r+=(w*(y-t)).sum(1)/(w*t*(1-t)).sum(1)
 assert np.isfinite(b).all() and np.max(abs(u))<1e-5
 bins=pd.qcut(p,10,labels=False,duplicates='drop');ece=0
 for j in np.unique(bins):
  ii=bins==j;obs=div(w[:,ii]@y[ii],w[:,ii].sum(1));ece+=abs(w[:,ii]@(p[ii]-y[ii]))/n
  cal.append([nm,tag,j+1,sum(ii),sum(y[ii]),p[ii].mean(),*ci(obs)])
 vals=dict(AUC=au,AP=pr,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),accuracy=(tp+tn)/n,PPV=div(tp,tp+fp),NPV=div(tn,tn+fn),F1=2*tp/(2*tp+fp+fn),Brier=w@((p-y)**2)/n,intercept=a,slope=b,CITL=r,ECE=ece,mean_prob=w@p/n,TP=tp,FP=fp,TN=tn,FN=fn)
 for k,val in vals.items():results.append([nm,tag,k,*ci(val)])
 return {k:vals[k] for k in ['AUC','AP','Brier','sensitivity','specificity','F1']}
def dca(y,p,w,nm):
 t=np.arange(1,81)/100;odds=t/(1-t);z=p[:,None]>=t
 nb=((w@(z*y[:,None]))-(w@(z*(1-y[:,None])))*odds)/len(y)
 allnb=((w@y)[:,None]-(w@(1-y))[:,None]*odds)/len(y)
 for j,tt in enumerate(t):dec.append([nm,tt,*ci(nb[:,j]),allnb[0,j],*ci(nb[:,j]-allnb[:,j])])
results=[];cal=[];dec=[];delta=[];scales=[];roc=[];prc=[]
names=['seven','six']
for tag in ['oof','test']:
 scores={};df=pd.read_csv(I/('development_896.csv' if tag=='oof' else 'temporal_test_768.csv'));yt=df.Y.values;w=weights(yt)
 for nm in names:
  v=pd.read_csv('predictions/'+nm+'_'+tag+'.csv',float_precision='round_trip');s=load('models/'+nm+'.json')
  assert np.array_equal(df.research_id,v.research_id) and np.array_equal(v.Y,yt)
  p=v.prob.values;z=v.pred.values
  assert np.array_equal(z,p>=s['cut'])
  for c in ['raw','platt','prob']:
   q=v[c].values;scales.append([nm,tag,c,q.mean(),auc(yt,q),ap(yt,q),np.mean((q-yt)**2)])
  scores[nm]=metrics(yt,p,z,w,nm,tag)
  if tag=='test':dca(yt,p,w,nm)
  f,t,_=roc_curve(yt,p,drop_intermediate=False);roc.extend(zip([nm]*len(f),[tag]*len(f),f,t))
  prec,rec,_=precision_recall_curve(yt,p);prc.extend(zip([nm]*len(rec),[tag]*len(rec),rec[::-1],prec[::-1]))
 for n in names[1:]:
  for m in scores[n]:delta.append([tag,'seven',n,m,*ci(scores['seven'][m]-scores[n][m])])
for name,dat,cols in [('performance',results,'name split metric value low high'),('calibration',cal,'name split bin n cases predicted observed low high'),('paired',delta,'split first second metric difference low high'),('DCA',dec,'name threshold model low high test_all delta delta_low delta_high'),('scales',scales,'name split scale mean AUC AP Brier'),('roc',roc,'name split fpr tpr'),('pr',prc,'name split recall precision')]:
 pd.DataFrame(dat,columns=cols.split()).to_csv('metrics/'+name+'.csv',index=False)
print('1000 paired patient bootstraps verified')
