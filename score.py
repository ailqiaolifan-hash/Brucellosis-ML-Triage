from develop import *
import lightgbm as lgb
for f,h in load('Analysis_Lock.json').items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
tfile=I/'temporal_test_768.csv'
assert hashlib.sha256(tfile.read_bytes()).hexdigest()==load(I/'SHA256_checksums.json')[tfile.name]
t=pd.read_csv(tfile)
assert t.research_id.nunique()==len(t)==768 and set(t.research_id).isdisjoint(d.research_id) and t.Y.sum()==192
cfg=load('models/design.json')
for n,ff in cfg['features'].items():
 a=load('models/'+n+'.json')
 o=pd.read_csv('predictions/'+n+'_oof.csv',float_precision='round_trip')
 fpr,tpr,th=roc_curve(o.Y,o.prob,drop_intermediate=False)
 assert th[np.argmax(tpr-fpr)]==a['cut'] and np.allclose(platt(o.raw.values,o.Y.values),a['ab'])
 assert a['use_platt']==(np.mean((o.platt-o.Y)**2)<np.mean((o.raw-o.Y)**2))
 m=lgb.Booster(model_file='models/'+n+'.txt')
 x=derive(t[raw].fillna(cfg['fill']))[ff]
 assert ff==a['features'] and np.isfinite(x.values).all()
 r=m.predict(x.values,num_threads=1);c=apply(r,a['ab']);p=c if a['use_platt'] else r
 sh=m.predict(x.values,pred_contrib=True,num_threads=1)
 assert max(abs(expit(sh.sum(1))-r))<1e-7
 out=pd.DataFrame(sh,columns=ff+['bias']);out.insert(0,'research_id',t.research_id)
 out.to_csv('predictions/'+n+'_SHAP.csv',index=False);x.to_csv('predictions/'+n+'_SHAP_inputs.csv',index=False)
 pd.Series(abs(sh[:,:-1]).mean(0),index=ff,name='mean_abs').sort_values(ascending=False).to_csv('metrics/'+n+'_importance.csv')
 z=pd.DataFrame(dict(research_id=t.research_id,Y=t.Y,raw=r,platt=c,prob=p,pred=(p>=a['cut']).astype(int)))
 z.to_csv('predictions/'+n+'_test.csv',index=False)
 print(n,auc(t.Y,p),ap(t.Y,p),pd.crosstab(t.Y,z.pred))
