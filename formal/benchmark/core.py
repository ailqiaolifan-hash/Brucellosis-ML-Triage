"""Reusable, fold-local preprocessing, classifiers, SHAP and evaluation."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu, chi2_contingency
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, ParameterGrid
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
    confusion_matrix, brier_score_loss)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import lightgbm as lgb
import xgboost as xgb
import optuna
import warnings

MODELS=['AdaBoost','DecisionTree','GradientBoosting','KNN','LightGBM','LogisticRegression','MLP','NaiveBayes','RandomForest','XGBoost']
DEM=['age_num','sex_male']

def indices(x,sixth):
    n,l,m,p=(x[c] for c in ['NEUT#','LYMPH#','MONO#','PLT'])
    div=lambda a,b: a/b.where(b>0,np.nan)
    out=pd.DataFrame({'NLR':div(n,l),'LMR':div(l,m),'PLR':div(p,l),'SII':div(p*n,l),'SIRI':div(n*m,l)},index=x.index)
    out[sixth]=div(n,p if sixth=='NPR' else m)
    return out.replace([np.inf,-np.inf],np.nan)

class Prep:
    """KNN uses only raw labs (never outcome, age or sex). Preserve observed raw values."""
    def __init__(self,cfg,scope='all'):
        self.cfg=cfg; self.scope=scope; self.labs=list(cfg['lab_features']); self.sixth=cfg['sixth_index']
    def _knn(self):
        return KNNImputer(n_neighbors=self.cfg['preprocessing']['knn_neighbors'],weights=self.cfg['preprocessing']['knn_weights'])
    def fit(self,x):
        if self.scope=='demographic': return self
        a=x[self.labs].astype(float)
        bad=a.isna().mean()>self.cfg['eligibility']['max_training_lab_missing_fraction']
        if bad.any() or a.isna().all().any(): raise ValueError(f'Training-fold missingness exceeds fixed panel rule: {list(a.columns[bad|a.isna().all()])}. Stop; review protocol, never drop columns silently.')
        self.scaler=StandardScaler().fit(a); self.imputer=self._knn().fit(self.scaler.transform(a))
        raw=self._labs(x); d=indices(raw,self.sixth)
        self.undefined_training_counts=d.isna().sum().to_dict(); self.ratio_scaler=None
        if self.cfg['preprocessing']['undefined_ratio_strategy']=='knn':
            if d.isna().all().any(): raise ValueError('A derived index is undefined for all training rows.')
            # Fit even when all training ratios are finite, for future zero denominators.
            self.ratio_scaler=StandardScaler().fit(d); self.ratio_imputer=self._knn().fit(self.ratio_scaler.transform(d))
        elif d.isna().any().any(): raise ValueError('Undefined training ratio; review zero denominator.')
        return self
    def _labs(self,x):
        a=x[self.labs].astype(float); v=self.scaler.inverse_transform(self.imputer.transform(self.scaler.transform(a)))
        v=np.where(a.notna(),a.to_numpy(),v)
        # Convex donor average should be nonnegative for nonnegative counts; eliminate roundoff only.
        for c in ['NEUT#','LYMPH#','MONO#','PLT']:
            j=self.labs.index(c); v[:,j]=np.maximum(v[:,j],0)
        return pd.DataFrame(v,index=x.index,columns=self.labs)
    def transform(self,x):
        if self.scope=='demographic': return x[DEM].astype(float).copy()
        a=self._labs(x); d=indices(a,self.sixth)
        if d.isna().any().any():
            if self.ratio_scaler is None: raise ValueError('Undefined evaluation ratio.')
            arr=self.ratio_scaler.inverse_transform(self.ratio_imputer.transform(self.ratio_scaler.transform(d)))
            d=pd.DataFrame(np.where(d.notna(),d.to_numpy(),arr),index=x.index,columns=d.columns)
        out=pd.concat([a,d],axis=1)
        if self.scope=='all': out=pd.concat([out,x[DEM].astype(float)],axis=1)
        elif self.scope=='no_sex': out=pd.concat([out,x[['age_num']].astype(float)],axis=1)
        if not np.isfinite(out.to_numpy()).all(): raise ValueError('Nonfinite transformed input.')
        return out

class CompletePrep:
    """No imputation in complete-case retraining."""
    def __init__(self,cfg): self.cfg=cfg
    def fit(self,x): self.transform(x); return self
    def transform(self,x):
        a=x[self.cfg['lab_features']].astype(float)
        out=pd.concat([a,indices(a,self.cfg['sixth_index']),x[DEM].astype(float)],axis=1)
        if not np.isfinite(out.to_numpy()).all(): raise ValueError('Incomplete case in no-imputation model.')
        return out

def splits(y,k,seed,groups=None):
    if np.bincount(np.asarray(y,dtype=int),minlength=2).min()<k: raise ValueError(f'Insufficient patients in a class for {k} folds')
    if groups is None:
        return list(StratifiedKFold(n_splits=k,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
    groups=np.asarray(groups)
    result=list(StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
    coverage=np.zeros(len(y),int)
    for tr,va in result:
        if set(groups[tr]) & set(groups[va]): raise ValueError('Patient cluster crosses a CV fold')
        if len(np.unique(np.asarray(y)[tr]))!=2 or len(np.unique(np.asarray(y)[va]))!=2: raise ValueError('Single-outcome grouped CV fold')
        coverage[va]+=1
    if not np.all(coverage==1): raise ValueError('Incomplete grouped OOF coverage')
    return result

def prepared_folds(x,y,k,cfg,seed,scope='all',complete=False):
    out=[]
    for tr,va in splits(y,k,seed,x['patient_key'] if 'patient_key' in x else None):
        prep=(CompletePrep(cfg) if complete else Prep(cfg,scope)).fit(x.iloc[tr])
        out.append((prep.transform(x.iloc[tr]),np.asarray(y)[tr],prep.transform(x.iloc[va]),np.asarray(y)[va],va))
    return out

# New, explicit search space. The manuscript did not archive exact old grids.
GRIDS={
'AdaBoost':{'n_estimators':[50,150],'learning_rate':[0.05,0.5]},
'DecisionTree':{'max_depth':[3,6,None],'min_samples_leaf':[5,15]},
'GradientBoosting':{'n_estimators':[100,200],'learning_rate':[0.03,0.1],'max_depth':[2,3]},
'KNN':{'n_neighbors':[5,11,21],'weights':['uniform','distance']},
'LightGBM':{'n_estimators':[100,250],'learning_rate':[0.03,0.07],'num_leaves':[7,15,31]},
'LogisticRegression':{'C':[0.1,1,10],'log_skew':[False,True]},
'MLP':{'hidden_layer_sizes':[(32,),(64,32)],'alpha':[0.001,0.01]},
'NaiveBayes':{'var_smoothing':[1e-9,1e-7,1e-5]},
'RandomForest':{'n_estimators':[200],'max_depth':[5,None],'min_samples_leaf':[2,8]},
'XGBoost':{'n_estimators':[100,250],'max_depth':[2,4],'learning_rate':[0.03,0.1]}}

def fit_model(name,params,x,y,cfg,seed):
    p=dict(params); log_skew=p.pop('log_skew',False); t=cfg['compute']['threads']
    if name=='AdaBoost': m=AdaBoostClassifier(random_state=seed,**p)
    elif name=='DecisionTree': m=DecisionTreeClassifier(random_state=seed,**p)
    elif name=='GradientBoosting': m=GradientBoostingClassifier(random_state=seed,**p)
    elif name=='KNN':
        if p.get('n_neighbors',5)>len(x): raise ValueError('Classifier k exceeds training size')
        m=KNeighborsClassifier(**p,n_jobs=t)
    elif name=='LightGBM': m=lgb.LGBMClassifier(objective='binary',verbosity=-1,random_state=seed,n_jobs=t,deterministic=True,force_col_wise=True,**p)
    elif name=='LogisticRegression': m=LogisticRegression(max_iter=3000,random_state=seed,**p)
    elif name=='MLP': m=MLPClassifier(max_iter=500,random_state=seed,**p)
    elif name=='NaiveBayes': m=GaussianNB(**p)
    elif name=='RandomForest': m=RandomForestClassifier(random_state=seed,n_jobs=t,**p)
    elif name=='XGBoost': m=xgb.XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=seed,n_jobs=t,**p)
    else: raise ValueError(name)
    if name in ('KNN','LogisticRegression','MLP','NaiveBayes'):
        steps=[]
        if name=='LogisticRegression' and log_skew and cfg['preprocessing']['lr_log_skew']:
            # Use only training-fold values to identify nonnegative skewed continuous variables.
            cols=[c for c in x.columns if c not in DEM and x[c].min()>=0 and abs(x[c].skew())>1]
            if cols: steps.append(('log1p',ColumnTransformer([('log',FunctionTransformer(np.log1p),cols)],remainder='passthrough')))
        steps.extend([('scale',StandardScaler()),('clf',m)]); m=Pipeline(steps)
    m.fit(x,y)
    return m

def prob(m,x):
    p=np.asarray(m.predict_proba(x))[:,list(m.classes_).index(1)]
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid positive-class probabilities')
    return p

def cv_scores(name,params,folds,cfg,seed,features=None,per_fold_features=None):
    scores=[]; preds=[]
    for i,(tr,ytr,va,yva,idx) in enumerate(folds):
        fs=per_fold_features[i] if per_fold_features is not None else (features if features is not None else list(tr.columns))
        m=fit_model(name,params,tr[fs],ytr,cfg,seed+i)
        p=prob(m,va[fs]); scores.append(roc_auc_score(yva,p)); preds.append((idx,p))
    return np.asarray(scores),preds

def tune_grid(name,folds,cfg,seed,log,context,features=None):
    grid=list(ParameterGrid(GRIDS[name])); grid=grid[:1] if cfg.get('smoke') else grid
    best=None
    for p in grid:
        if name=='KNN' and p['n_neighbors']>min(len(f[0]) for f in folds): continue
        s,_=cv_scores(name,p,folds,cfg,seed,features)
        row={'context':context,'algorithm':name,'stage':'grid','params':p,'fold_auc':s.tolist(),'mean_auc':float(s.mean())}; log.append(row)
        if best is None or s.mean()>best[0]: best=(float(s.mean()),p)
    if best is None: raise ValueError(f'No feasible grid candidate for {name}')
    return best

def suggest(trial,name,min_n):
    if name=='LightGBM': return {'n_estimators':trial.suggest_int('n_estimators',80,400,step=40),'learning_rate':trial.suggest_float('learning_rate',.01,.12,log=True),'num_leaves':trial.suggest_int('num_leaves',7,31),'min_child_samples':trial.suggest_int('min_child_samples',5,30),'reg_lambda':trial.suggest_float('reg_lambda',1e-3,5,log=True)}
    if name=='XGBoost': return {'n_estimators':trial.suggest_int('n_estimators',80,400,step=40),'max_depth':trial.suggest_int('max_depth',2,6),'learning_rate':trial.suggest_float('learning_rate',.01,.15,log=True),'subsample':trial.suggest_float('subsample',.7,1.),'colsample_bytree':trial.suggest_float('colsample_bytree',.6,1.)}
    if name=='GradientBoosting': return {'n_estimators':trial.suggest_int('n_estimators',60,300,step=30),'max_depth':trial.suggest_int('max_depth',1,4),'learning_rate':trial.suggest_float('learning_rate',.01,.2,log=True)}
    if name=='RandomForest': return {'n_estimators':trial.suggest_int('n_estimators',100,400,step=50),'max_depth':trial.suggest_categorical('max_depth',[4,8,12,None]),'min_samples_leaf':trial.suggest_int('min_samples_leaf',1,12)}
    if name=='DecisionTree': return {'max_depth':trial.suggest_categorical('max_depth',[2,3,4,6,10,None]),'min_samples_leaf':trial.suggest_int('min_samples_leaf',2,20)}
    if name=='AdaBoost': return {'n_estimators':trial.suggest_int('n_estimators',50,250,step=25),'learning_rate':trial.suggest_float('learning_rate',.02,1.,log=True)}
    if name=='KNN': return {'n_neighbors':trial.suggest_int('n_neighbors',1,min(25,min_n)),'weights':trial.suggest_categorical('weights',['uniform','distance'])}
    if name=='LogisticRegression': return {'C':trial.suggest_float('C',.01,20,log=True),'log_skew':trial.suggest_categorical('log_skew',[False,True])}
    if name=='MLP': return {'hidden_layer_sizes':(trial.suggest_int('hidden_units',16,64,step=16),),'alpha':trial.suggest_float('alpha',1e-4,.1,log=True)}
    if name=='NaiveBayes': return {'var_smoothing':trial.suggest_float('var_smoothing',1e-10,1e-4,log=True)}
    raise ValueError(name)

def tune_optuna(name,folds,per_fold_features,initial,cfg,seed,log,context):
    best_s,_=cv_scores(name,initial,folds,cfg,seed,per_fold_features=per_fold_features)
    best=(float(best_s.mean()),initial)
    log.append({'context':context,'algorithm':name,'stage':'reduced_grid_incumbent','params':initial,'fold_auc':best_s.tolist(),'mean_auc':best[0]})
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed))
    def obj(trial):
        nonlocal best
        p=suggest(trial,name,min(len(f[0]) for f in folds)); s,_=cv_scores(name,p,folds,cfg,seed,per_fold_features=per_fold_features)
        v=float(s.mean()); log.append({'context':context,'algorithm':name,'stage':'reduced_optuna','params':p,'trial':trial.number,'fold_auc':s.tolist(),'mean_auc':v})
        if v>best[0]: best=(v,p)
        return v
    study.optimize(obj,n_trials=cfg['selection']['optuna_trials'])
    return best[1]


def explain(model,x,background,cfg,seed):
    """Return additive contributions, base, scale, method. Native TreeSHAP where verified; otherwise deterministic permutation estimate."""
    p=prob(model,x); sv=base=None; method='TreeSHAP'
    try:
        if isinstance(model,lgb.LGBMClassifier):
            a=np.asarray(model.booster_.predict(x,pred_contrib=True)); sv,base=a[:,:-1],a[:,-1]
        elif isinstance(model,xgb.XGBClassifier):
            a=model.get_booster().predict(xgb.DMatrix(x,feature_names=list(x.columns)),pred_contribs=True); sv,base=a[:,:-1],a[:,-1]
        elif isinstance(model,(RandomForestClassifier,DecisionTreeClassifier,GradientBoostingClassifier)):
            import shap
            expl=shap.TreeExplainer(model)(x,check_additivity=False); sv=np.asarray(expl.values); base=np.asarray(expl.base_values)
            if sv.ndim==3: sv=sv[:,:,1]; base=base[:,1] if base.ndim==2 else base[1]
            base=np.broadcast_to(base,(len(x),)).copy()
        if sv is not None:
            score=sv.sum(1)+base
            if np.allclose(score,p,atol=2e-6,rtol=2e-6): return sv,base,'probability',method
            if np.allclose(expit(score),p,atol=2e-6,rtol=2e-6): return sv,base,'log_odds',method
    except Exception as exc:
        warnings.warn(f'Native TreeSHAP unavailable ({type(exc).__name__}); using permutation estimate.')
    # Estimate interventional SHAP with whole-row background draws and random feature order.
    # Telescoping paths preserve additivity; approximation error affects attribution, not predictions.
    rng=np.random.default_rng(seed); a=x.to_numpy(); bg=background.to_numpy(); n,d=a.shape
    sv=np.zeros((n,d)); base=np.zeros(n); draws=cfg['selection']['permutation_draws']
    for _ in range(draws):
        order=rng.permutation(d); start=bg[rng.integers(0,len(bg),size=n)].copy()
        for lo in range(0,n,128):
            hi=min(n,lo+128); cur=start[lo:hi].copy(); path=[cur.copy()]
            for j in order:
                cur[:,j]=a[lo:hi,j]; path.append(cur.copy())
            pred=prob(model,pd.DataFrame(np.concatenate(path,axis=0),columns=x.columns)).reshape(d+1,hi-lo)
            base[lo:hi]+=pred[0]
            sv[lo:hi,order]+=np.diff(pred,axis=0).T
    sv/=draws; base/=draws
    if not np.allclose(sv.sum(1)+base,p,atol=2e-6,rtol=2e-6): raise ValueError('SHAP reconstruction failed')
    return sv,base,'probability',f'permutation_estimate_{draws}_draws'


def rank_features(name,params,folds,cfg,seed):
    vals=[]; methods=set(); scales=set()
    for i,(tr,ytr,va,yva,idx) in enumerate(folds):
        m=fit_model(name,params,tr,ytr,cfg,seed+i)
        maxrows=cfg['selection']['rank_max_rows']; xx=va if not maxrows or len(va)<=maxrows else va.sample(maxrows,random_state=seed+i)
        sv,_,scale,method=explain(m,xx,tr,cfg,seed+i)
        vals.append(pd.DataFrame(np.abs(sv),columns=tr.columns)); methods.add(method); scales.add(scale)
    if len(scales)!=1: raise ValueError('SHAP ranking folds use inconsistent output scales')
    s=pd.concat(vals).mean().sort_values(ascending=False,kind='stable')
    return s,list(methods),next(iter(scales)),sum(len(a) for a in vals)


def youden(y,p):
    f,t,th=roc_curve(y,p,drop_intermediate=False); ok=np.isfinite(th)
    # deterministic: ties choose the lowest threshold (higher sensitivity)
    j=t-f; best=np.max(j[ok]); return float(np.min(th[ok & np.isclose(j,best,atol=1e-12,rtol=0)]))

def metrics(y,p,threshold):
    y=np.asarray(y); p=np.asarray(p); tn,fp,fn,tp=confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
    safe=lambda a,b: float(a/b) if b else np.nan
    se=safe(tp,tp+fn); sp=safe(tn,tn+fp); two=len(np.unique(y))==2
    return {'n':len(y),'cases':int(tp+fn),'controls':int(tn+fp),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'roc_auc':float(roc_auc_score(y,p)) if two else np.nan,'pr_auc':float(average_precision_score(y,p)) if two else np.nan,'accuracy':safe(tp+tn,len(y)),'sensitivity':se,'specificity':sp,'ppv':safe(tp,tp+fp),'npv':safe(tn,tn+fn),'f1':safe(2*tp,2*tp+fp+fn),'balanced_accuracy':(se+sp)/2,'brier':float(np.mean((y-p)**2)) if len(y) else np.nan}

METRIC_KEYS=['roc_auc','pr_auc','accuracy','sensitivity','specificity','ppv','npv','f1','balanced_accuracy','brier']
def bootstrap_rows(y,n,seed,groups=None):
    """Cluster resampling preserves all records of a sampled patient key."""
    y=np.asarray(y); rng=np.random.default_rng(seed)
    if groups is not None:
        groups=np.asarray(groups); unique=np.unique(groups)
        members=[np.flatnonzero(groups==g) for g in unique]
        for _ in range(n):
            yield np.concatenate([members[j] for j in rng.integers(len(members),size=len(members))])
    else:
        strata=[np.flatnonzero(y==v) for v in [0,1]]
        for _ in range(n):
            yield np.concatenate([rng.choice(g,len(g),replace=True) for g in strata if len(g)])

def intervals(y,p,t,n,seed,groups=None):
    y=np.asarray(y); p=np.asarray(p); a=metrics(y,p,t); rng=np.random.default_rng(seed)
    boot=[]
    if len(y):
        for idx in bootstrap_rows(y,n,seed,groups):
            m=metrics(y[idx],p[idx],t)
            boot.append([m[k] for k in METRIC_KEYS])
    a['bootstrap_unit']='patient_key_cluster' if groups is not None else 'stratified_record'
    a['n_patient_keys']=int(len(np.unique(groups))) if groups is not None else len(y)
    for i,k in enumerate(METRIC_KEYS):
        vs=np.array(boot)[:,i] if boot else np.array([]); vs=vs[np.isfinite(vs)]
        a[k+'_lo'],a[k+'_hi']=(np.quantile(vs,[.025,.975]).tolist() if len(vs) else [np.nan,np.nan]); a[k+'_bootstrap_valid']=len(vs)
    return a

def calibration(y,p,bins):
    y=np.asarray(y); p=np.asarray(p); z=np.clip(p,1e-6,1-1e-6); n=len(y)
    # Quantile bins reproduce the original R manuscript figure.
    bi=np.asarray(pd.qcut(p,q=bins,labels=False,duplicates='drop')); rows=[]
    if np.isnan(bi).all(): bi=np.zeros(n,dtype=int)
    for i in sorted(np.unique(bi)):
        ix=bi==i
        if ix.any(): rows.append({'bin':i,'n':int(ix.sum()),'mean_predicted':float(p[ix].mean()),'observed':float(y[ix].mean())})
    ece=sum(r['n']*abs(r['observed']-r['mean_predicted']) for r in rows)/n
    # Joint logistic recalibration intercept and slope (descriptive, not applied to primary predictions).
    from scipy.optimize import minimize
    zz=logit(z)
    if np.std(zz)<1e-10 or len(np.unique(y))<2: intercept=slope=np.nan
    else:
        def fun(b):
            v=b[0]+b[1]*zz; return np.logaddexp(0,v).sum()-y@v
        res=minimize(fun,[0.,1.],method='BFGS'); intercept,slope=res.x if res.success or np.linalg.norm(res.jac)<1e-3 else (np.nan,np.nan)
    from scipy.optimize import minimize_scalar
    citl=minimize_scalar(lambda a: np.logaddexp(0,a+zz).sum()-y@(a+zz),bounds=(-20,20),method='bounded').x if len(np.unique(y))==2 else np.nan
    return rows,{'brier':float(np.mean((y-p)**2)),'ece':float(ece),'calibration_intercept':float(intercept),'calibration_slope':float(slope),'calibration_in_the_large':float(citl),'probability_clip':1e-6,'bins':bins,'binning':'quantile','nonempty_bins':len(rows)}

def prevalence_table(y,p,t,prevs):
    m=metrics(y,p,t); se,sp=m['sensitivity'],m['specificity']; out=[]
    for pi in prevs:
        tp=pi*se; fp=(1-pi)*(1-sp); fn=pi*(1-se); tn=(1-pi)*sp
        out.append({'prevalence':pi,'threshold':t,'sensitivity':se,'specificity':sp,'ppv':tp/(tp+fp) if tp+fp else np.nan,'npv':tn/(tn+fn) if tn+fn else np.nan,'missed_per_1000':1000*fn,'tests_per_1000':1000*(tp+fp),'tests_avoided_per_1000':1000*(tn+fn)})
    return out

def dca(y,p,thresholds,pi,source_pi,adjust,n_boot,seed,groups=None):
    # Prior-odds adjustment is a sensitivity scenario, not external calibration.
    y=np.asarray(y); p=np.asarray(p); ts=np.asarray(thresholds)
    if adjust: p=expit(logit(np.clip(p,1e-9,1-1e-9))+logit(pi)-logit(source_pi))
    pos=p[y==1]; neg=p[y==0]; a=pos[:,None]>=ts; b=neg[:,None]>=ts; w=ts/(1-ts)
    point=pi*a.mean(0)-(1-pi)*b.mean(0)*w
    boots=[]
    for idx in bootstrap_rows(y,n_boot,seed,groups):
        yy=y[idx]; pp=p[idx]
        if len(np.unique(yy))<2: continue
        bp=pi if adjust else float(yy.mean())
        boots.append(bp*(pp[yy==1,None]>=ts).mean(0)-(1-bp)*(pp[yy==0,None]>=ts).mean(0)*w)
    lo,hi=np.quantile(boots,[.025,.975],axis=0)
    return [{'target_prevalence':pi,'source_prevalence':source_pi,'prior_adjusted':adjust,'threshold':t,'model':v,'lower':l,'upper':h,'test_all':pi-(1-pi)*t/(1-t),'test_none':0.} for t,v,l,h in zip(ts,point,lo,hi)]
