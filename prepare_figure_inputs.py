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
from scipy.stats import mannwhitneyu,chi2_contingency
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
D=Path('plots/data');D.mkdir(exist_ok=True,parents=True)
def save(z,n):
 pd.DataFrame(z).to_csv(D/(n+'.csv'),index=False,float_format='%.17g')
def rd(n):return pd.read_csv(n+'.csv',float_precision='round_trip')
s=load('models/seven.json');ff=s['features'];cut=s['cut']
t=pd.read_csv(I/'temporal_test_768.csv');x=pd.concat([d,t],ignore_index=True)
assert len(x)==1664 and x.research_id.is_unique
assert t.Y.sum()==192 and len(t)==768 and len(d)==896 and d.Y.sum()==224
assert x[['Age','Sex']].notna().all().all() and x[labs].isna().sum(axis=1).max()<=8
xx=derive(x[raw]);tab=[]
for f in xx:
 a,b=[xx.loc[x.Y==i,f].dropna() for i in [0,1]]
 def fmt(v):
  if f=='Sex':return '%d (%.2f%%)'%(sum(v),100*v.mean())
  return '%.2f (%.2f–%.2f)'%(v.median(),v.quantile(.25),v.quantile(.75))
 p=chi2_contingency(pd.crosstab(x.Y,x.Sex),correction=False)[1] if f=='Sex' else mannwhitneyu(a,b,method='asymptotic').pvalue
 tab.append([f,fmt(a),fmt(b),p,len(a),len(b)])
tab=pd.DataFrame(tab,columns='feature controls cases p n0 n1'.split())
tab['FDR']=(tab.p.sort_values()*len(tab)/np.arange(1,len(tab)+1)).iloc[::-1].cummin().clip(upper=1)
save(tab,'Table1')
print(tab[tab.feature.isin(ff+['Alb','TP','ALT','AST'])].to_string(index=False))
def est(y,p,cut,bt=None):
 y=np.asarray(y);p=np.asarray(p);z=p>=cut;w=weights(y);n=len(y)
 tp=w@(y*z);fp=w@((1-y)*z);fn=w@(y*(~z));tn=w@((1-y)*(~z))
 if min(y.sum(),n-y.sum())<15:
  w=w[((w@y)>0)&((w@y)<n)]
  au,pr=disc(y,p,w)
 else:au,pr=disc(y,p,w)
 se=div(tp,tp+fn);sc=div(tn,tn+fp)
 vals=dict(roc_auc=au,pr_auc=pr,sensitivity=se,specificity=sc,accuracy=(tp+tn)/n,ppv=div(tp,tp+fp),npv=div(tn,tn+fn),f1=div(2*tp,2*tp+fp+fn),balanced_accuracy=(se+sc)/2,brier=w@((p-y)**2)/n,tp=tp,fp=fp,tn=tn,fn=fn)
 if bt:save({k:v[1:] for k,v in vals.items()},'bootstrap_'+bt)
 o=dict(n=n,cases=sum(y),controls=n-sum(y),threshold=cut)
 for k,v in vals.items():o[k],o[k+'_lo'],o[k+'_hi']=ci(v);o[k+'_bootstrap_valid']=np.isfinite(v[1:]).sum()
 return o
meta=dict(intercept=s['ab'][0],slope=s['ab'][1],algorithm='LightGBM',benchmark_first='LightGBM',n_features=7,n_candidates=44,cohort_unit='patients',mean_15fold_auc=s['best15'],development_n=896,validation_n=768,bootstrap_replicates=1000,threshold=cut,shap_scale='log_odds')
save(dict(key=list(meta),value=list(meta.values())),'run_metadata')
save(dict(feature=ff),'locked_features')
save(dict(n=[297,1079,896,768],included=[0,0,1,1]),'flow')
curve=rd('selection/44').rename(columns={'mean':'mean_auc','sd':'sd_auc','se':'se_auc',**{'auc'+str(i):'fold%d_auc'%i for i in range(1,6)}});curve['one_se_selected']=curve.k==6;save(curve,'greedy_incremental_auc')
P=rd('metrics/performance');pms=[];css=[];mapping={'oof':'development_oof','test':'validation'}
for tag,lab in mapping.items():
 v=rd('predictions/seven_'+tag);assert (v.research_id==(d if tag=='oof' else t).research_id).all()
 save(dict(patient_id=['P%d'%(i+(0 if tag=='oof' else len(d))) for i in range(len(v))],y=v.Y,probability=v.prob,raw=v.raw),'development_oof' if tag=='oof' else 'test_predictions')
 pm=est(v.Y,v.prob,cut,lab);pms.append(dict(split=lab,model='primary_selected',**pm))
 css.append(dict(split=lab,ece=P.query('name=="seven" and split==@tag and metric=="ECE"').value.iloc[0],brier=pm['brier']))
save(pms,'primary_metrics');save(css,'calibration_summary')
b=rd('metrics/calibration').query('name=="seven"').copy();b['bin']-=1;b['split']=b.split.map(mapping);save(b.rename(columns={'predicted':'mean_predicted'}),'calibration_points')
names=dict(LGB='LightGBM',XGB='XGBoost',RF='RandomForest',GB='GradientBoosting',Ada='AdaBoost',KNN='KNN',LR='LogisticRegression',MLP='MLP',DT='DecisionTree',NB='NaiveBayes')
u=rd('benchmark/outer_predictions');assert (u.research_id==d.research_id).all()
ten=[];bench=[];ranking=[];bb=rd('benchmark/best')
for a,n in names.items():
 score=u[a].values;fp,tp,h=roc_curve(y,score,drop_intermediate=False);ct=h[np.argmax(tp-fp)]
 stats=est(y,score,ct);bench.append(dict(algorithm=n,**stats))
 ten.append(pd.DataFrame(dict(algorithm=n,y=y,probability=score,patient_id=['P%d'%i for i in range(len(y))])))
 z=bb[(bb.algorithm==a)&(bb.outer>0)]
 ranking.append(dict(algorithm=n,mean_cv_roc_auc=z.outer_auc.mean(),sd_cv_roc_auc=z.outer_auc.std(),se_cv_roc_auc=z.outer_auc.sem(),pooled_oof_auc=stats['roc_auc'],ap=z.outer_ap.mean(),sd_ap=z.outer_ap.std()))
save(pd.concat(ten),'ten_model_oof');save(bench,'bench');save(pd.DataFrame(ranking).sort_values('mean_cv_roc_auc',ascending=False),'algorithm_ranking')
save(bb[bb.outer>0].assign(algorithm=bb.algorithm.map(names)).rename(columns={'outer':'outer_fold','outer_auc':'roc_auc'})[['algorithm','outer_fold','roc_auc']],'algorithm_fold_metrics')
sh=[]
for i,(tr,va) in enumerate(sp[:5]):
 par=json.loads(bb[(bb.algorithm=='LGB')&(bb.outer==i+1)].params.iloc[0]);a,b,z=prep(d.iloc[tr],d.iloc[va],F)
 m=model('LGB',par).fit(a,b);h=m.booster_.predict(z,pred_contrib=True)
 assert np.allclose(expit(h.sum(1)),u.LGB.values[va])
 sh.append(pd.DataFrame(h[:,:-1],columns=F).assign(patient_id=['P%d'%j for j in va]).melt(id_vars='patient_id',var_name='feature',value_name='shap_value'))
sh=pd.concat(sh);save(sh,'cross_fitted_shap_long');save(sh.assign(mean_abs_shap=sh.shap_value.abs()).groupby('feature').mean_abs_shap.mean().reset_index(),'cross_fitted_shap_ranking')
sv=rd('predictions/seven_SHAP');sx=rd('predictions/seven_SHAP_inputs');assert (sv.research_id==v.research_id).all()
save(pd.concat([pd.DataFrame(dict(patient_id=['P%d'%(i+len(d)) for i in range(len(t))],feature=f,feature_value=sx[f],shap_value=sv[f],base_value=sv.bias,imputed=derive(t[raw])[f].isna())) for f in ff]),'validation_shap_long')
save(rd('metrics/seven_importance').rename(columns={'Unnamed: 0':'feature'}),'temporal_rank')
print('SHAP',[(f,sv.loc[sx[f]<=sx[f].quantile(.25),f].mean().round(3),sv.loc[sx[f]>=sx[f].quantile(.75),f].mean().round(3)) for f in ff])
groups={'Brucellosis vs fever':t.group!='J','Brucellosis vs arthritis':t.group!='F','Female':t.Sex==0,'Male':t.Sex==1,'Age 18–39':t.Age<40,'Age 40–59':t.Age.between(40,59),'Age 60–74':t.Age.between(60,74),'Age ≥75':t.Age>=75}
sg=[];sens=[]
def sub(label,ii,p,c):
 a=est(t.Y[ii],np.array(p)[ii],c)
 return dict(group=f"{label} ({a['cases']}/{a['controls']})",stratum='test',**a)
for key,ii in groups.items():sg.append(sub(key,ii,v.prob,cut))
save(sg,'subgroup_metrics')
allrows=t.Y>=0
for nm in ['dropSex','dropBoth']:
 pred=rd('predictions/'+nm+'_test');c=load('models/'+nm+'.json')['cut']
 for label,ii in [('All',allrows),('Female',t.Sex==0),('Male',t.Sex==1)]:sens.append(sub(nm+' '+label,ii,pred.prob,c))
for label,cols in [('43 labs',labs),('36 labs',[f for f in F if f in labs]),('7 inputs',['Age','Sex','GGT','NEUT#','PLT','LYMPH#','EO%','MicroR'])]:
 mask=t[cols].isna().any(axis=1)
 sens.append(sub('Complete '+label,~mask,v.prob,cut));sens.append(sub('Any missing '+label,allrows,mask.astype(float),.5))
 print(label,'missing by label',pd.crosstab(t.Y,mask).values.tolist())
for label,df,te in [('Age and sex',d[['Age','Sex']],t[['Age','Sex']]),('43 missing indicators',d[labs].isna().astype(float),t[labs].isna().astype(float))]:
 o=np.zeros(len(y))
 for i,j in sp[:5]:o[j]=make_pipeline(StandardScaler(),LogisticRegression()).fit(df.iloc[i],y[i]).predict_proba(df.iloc[j])[:,1]
 fp,tp,h=roc_curve(y,o);pred=make_pipeline(StandardScaler(),LogisticRegression()).fit(df,y).predict_proba(te)[:,1]
 sens.append(sub(label,allrows,pred,h[np.argmax(tp-fp)]))
save(sens,'sensitivity')
print(pd.DataFrame(sg+sens)[['group','roc_auc','roc_auc_lo','roc_auc_hi','sensitivity','specificity','tp','fn']].round(4).to_string(index=False))
shab=[]
for rem in ff:
 fs=[a for a in ff if a!=rem];a,b,z=prep(d,t,fs);q=predict('LGB',s['params'],a,b,z)
 w=weights(t.Y);au,_=disc(t.Y.values,q,w);orig,_=disc(t.Y.values,v.prob.values,w)
 shab.append([rem,*ci(au),*ci(orig-au)])
save(pd.DataFrame(shab,columns='removed auc low high difference dlow dhigh'.split()),'ablation')
print('rho',derive(d[raw])[['SII','LYMPH%','NEUT#']].corr('spearman'))
base=rd('metrics/DCA').query("name=='seven'").rename(columns={'low':'lower','high':'upper'}).assign(scenario='observed_validation_sample',target_prevalence=.25,prior_adjusted=False,source_prevalence=.25)
scens=[base];pv=[];yy=t.Y.values;w=weights(yy);pos=w@yy;neg=len(t)-pos;se=w@(yy*v.pred.values)/pos;fpr=w@((1-yy)*v.pred.values)/neg
for pi in [.01,.02,.05,.1,.2]:
 q=expit(logit(v.prob.values)+logit(pi)-logit(.25));th=np.arange(10,51)/1000
 z=q[:,None]>=th;odds=th/(1-th);nb=pi*(w@(z*yy[:,None]))/pos[:,None]-(1-pi)*(w@(z*(1-yy[:,None])))/neg[:,None]*odds
 ref=pi-(1-pi)*odds;lo,hi=np.quantile(nb[1:],[.025,.975],axis=0)
 scens.append(pd.DataFrame(dict(threshold=th,model=nb[0],lower=lo,upper=hi,test_all=ref,delta=nb[0]-ref,delta_low=lo-ref,delta_high=hi-ref,scenario='assumed_target_prevalence_prior_shift',target_prevalence=pi,prior_adjusted=True,source_prevalence=.25)))
 pp=se*pi+fpr*(1-pi);pv.append([pi,*ci(se*pi/pp),*ci((1-fpr)*(1-pi)/(1-pp)),1000*pi*(1-se[0]),1000*pp[0],1000*(1-pp[0])])
save(pd.concat(scens),'dca_coordinates');save(pd.DataFrame(pv,columns='pi ppv pl ph npv nl nh miss tests avoided'.split()),'pv')
