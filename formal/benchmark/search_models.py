"""Prespecified estimator factory and conditional search spaces for round 2."""
import itertools, json, warnings
import numpy as np
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import ParameterGrid
from sklearn.exceptions import ConvergenceWarning
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from core import DEM,prob
from sklearn.metrics import roc_auc_score

MODELS=['AdaBoost','DecisionTree','GradientBoosting','KNN','LightGBM','LogisticRegression','MLP','NaiveBayes','RandomForest','XGBoost']
# Compact factorial coarse grids. Extra paired parameter settings are specified below.
GRIDS={
'AdaBoost':{'n_estimators':[50,150,300],'learning_rate':[.03,.3,.8],'base_depth':[1,2]},
'DecisionTree':{'max_depth':[2,4,8,None],'min_samples_leaf':[2,10,25],'ccp_alpha':[0.,.002]},
'GradientBoosting':{'n_estimators':[80,200,400],'learning_rate':[.03,.1],'max_depth':[1,2,3]},
'KNN':{'n_neighbors':[3,7,15,31,51],'weights':['uniform','distance'],'p':[1,2]},
'LightGBM':{'n_estimators':[100,300,600],'learning_rate':[.02,.07],'num_leaves':[7,15,31]},
'LogisticRegression':{'C':[.003,.03,.3,3,30],'penalty':['l1','l2'],'log_skew':[False,True]},
'MLP':{'hidden_arch':['32','64','64x32'],'alpha':[.0001,.01,.1],'learning_rate_init':[.0005,.003]},
'NaiveBayes':{'var_smoothing':[1e-12,1e-11,1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1]},
'RandomForest':{'n_estimators':[150,400],'max_depth':[4,8,None],'min_samples_leaf':[2,8],'max_features':['sqrt',.6]},
'XGBoost':{'n_estimators':[100,300,600],'max_depth':[2,4,6],'learning_rate':[.02,.08]},
'CatBoost':{'iterations':[100,300,600],'depth':[3,5,7],'learning_rate':[.02,.08]}}
# Every grid point maps to a valid Optuna point via explicit remaining defaults.
SEARCH_DEFAULTS={
'AdaBoost':{'base_leaf':1},
'DecisionTree':{'min_samples_split':2,'criterion':'gini','max_features':1.},
'GradientBoosting':{'min_samples_leaf':3,'min_samples_split':2,'subsample':1.,'max_features':1.},
'KNN':{},
'LightGBM':{'max_depth':-1,'min_child_samples':20,'min_child_weight':.001,'reg_alpha':0.,'reg_lambda':0.,'subsample':1.,'subsample_freq':0,'colsample_bytree':1.,'min_split_gain':0.},
'LogisticRegression':{},
'MLP':{'activation':'relu','batch_size':64},
'NaiveBayes':{},
'RandomForest':{'min_samples_split':2,'criterion':'gini','max_samples':1.},
'XGBoost':{'min_child_weight':1.,'gamma':0.,'reg_alpha':0.,'reg_lambda':1.,'subsample':1.,'colsample_bytree':1.},
'CatBoost':{'l2_leaf_reg':3.,'random_strength':1.,'rsm':1.,'bootstrap_type':'Bayesian','bagging_temperature':1.}}

def grid_points(name):
    return [{**SEARCH_DEFAULTS[name],**p} for p in ParameterGrid(GRIDS[name])]

def suggest(t,name,min_n):
    I=t.suggest_int; F=t.suggest_float; C=t.suggest_categorical
    if name=='LightGBM':
        depth=C('max_depth',[-1,2,3,4,5,6,7,8,9,10]); leaves=I('num_leaves',4,63); leaves=min(leaves,2**depth) if depth>0 else leaves
        sub=F('subsample',.6,1.); freq=C('subsample_freq',[0,1,2,3,4,5]);
        # If subsampling disabled, make the effective fraction explicit.
        return {'n_estimators':I('n_estimators',50,1000),'learning_rate':F('learning_rate',.005,.15,log=True),'num_leaves':leaves,'max_depth':depth,'min_child_samples':I('min_child_samples',5,80),'min_child_weight':F('min_child_weight',.001,10,log=True),'reg_alpha':F('reg_alpha',0,10),'reg_lambda':F('reg_lambda',0,10),'subsample':sub if freq else 1.,'subsample_freq':freq,'colsample_bytree':F('colsample_bytree',.5,1.),'min_split_gain':F('min_split_gain',0,.5)}
    if name=='XGBoost': return {'n_estimators':I('n_estimators',50,1000),'max_depth':I('max_depth',2,8),'learning_rate':F('learning_rate',.005,.2,log=True),'min_child_weight':F('min_child_weight',.1,20,log=True),'gamma':F('gamma',0,5),'reg_alpha':F('reg_alpha',0,10),'reg_lambda':F('reg_lambda',0,20),'subsample':F('subsample',.6,1.),'colsample_bytree':F('colsample_bytree',.5,1.)}
    if name=='CatBoost':
        p={'iterations':I('iterations',100,1000),'depth':I('depth',3,8),'learning_rate':F('learning_rate',.005,.2,log=True),'l2_leaf_reg':F('l2_leaf_reg',.01,30,log=True),'random_strength':F('random_strength',0,5),'rsm':F('rsm',.5,1.),'bootstrap_type':C('bootstrap_type',['Bayesian','Bernoulli'])}
        if p['bootstrap_type']=='Bayesian':p['bagging_temperature']=F('bagging_temperature',0,5)
        else:p['subsample']=F('subsample',.6,1.)
        return p
    if name=='RandomForest':return {'n_estimators':I('n_estimators',100,600),'max_depth':C('max_depth',[None,3,4,5,6,8,10,12,16]),'min_samples_leaf':I('min_samples_leaf',1,30),'min_samples_split':I('min_samples_split',2,40),'max_features':C('max_features',['sqrt','log2',.25,.4,.6,.8,1.]),'criterion':C('criterion',['gini','entropy']),'max_samples':F('max_samples',.6,1.)}
    if name=='GradientBoosting':return {'n_estimators':I('n_estimators',50,600),'learning_rate':F('learning_rate',.005,.2,log=True),'max_depth':I('max_depth',1,5),'min_samples_leaf':I('min_samples_leaf',1,30),'min_samples_split':I('min_samples_split',2,40),'subsample':F('subsample',.6,1.),'max_features':F('max_features',.4,1.)}
    if name=='AdaBoost':return {'n_estimators':I('n_estimators',30,500),'learning_rate':F('learning_rate',.01,1.,log=True),'base_depth':I('base_depth',1,3),'base_leaf':I('base_leaf',1,20)}
    if name=='DecisionTree':return {'max_depth':C('max_depth',[None,2,3,4,5,6,8,10,15]),'min_samples_leaf':I('min_samples_leaf',1,40),'min_samples_split':I('min_samples_split',2,50),'ccp_alpha':F('ccp_alpha',0,.02),'criterion':C('criterion',['gini','entropy']),'max_features':C('max_features',[.5,.7,1.])}
    if name=='KNN':return {'n_neighbors':I('n_neighbors',1,min(80,min_n)),'weights':C('weights',['uniform','distance']),'p':C('p',[1,2])}
    if name=='LogisticRegression':return {'C':F('C',.0001,100,log=True),'penalty':C('penalty',['l1','l2']),'log_skew':C('log_skew',[False,True])}
    if name=='MLP':return {'hidden_arch':C('hidden_arch',['16','32','64','128','32x16','64x32','128x64']),'alpha':F('alpha',1e-5,1,log=True),'learning_rate_init':F('learning_rate_init',.0001,.02,log=True),'activation':C('activation',['relu','tanh']),'batch_size':C('batch_size',[32,64,128])}
    if name=='NaiveBayes':return {'var_smoothing':F('var_smoothing',1e-12,.1,log=True)}
    raise ValueError(name)

def make_model(name,params,seed,x):
    p=dict(params); log_skew=p.pop('log_skew',False)
    if name=='AdaBoost':
        if 'base_depth' in p or 'base_leaf' in p:
            p['estimator']=DecisionTreeClassifier(max_depth=p.pop('base_depth',1),min_samples_leaf=p.pop('base_leaf',1),random_state=seed)
        m=AdaBoostClassifier(random_state=seed,**p)
    elif name=='DecisionTree':m=DecisionTreeClassifier(random_state=seed,**p)
    elif name=='GradientBoosting':m=GradientBoostingClassifier(random_state=seed,**p)
    elif name=='KNN':m=KNeighborsClassifier(n_jobs=1,**p)
    elif name=='LightGBM':m=LGBMClassifier(objective='binary',verbosity=-1,random_state=seed,n_jobs=1,deterministic=True,force_col_wise=True,**p)
    elif name=='LogisticRegression':m=LogisticRegression(max_iter=3000,random_state=seed,solver='liblinear' if 'penalty' in p else 'lbfgs',**p)
    elif name=='MLP':
        if 'hidden_arch' in p:p['hidden_layer_sizes']=tuple(int(v) for v in p.pop('hidden_arch').split('x'))
        m=MLPClassifier(max_iter=500,random_state=seed,**p)
    elif name=='NaiveBayes':m=GaussianNB(**p)
    elif name=='RandomForest':m=RandomForestClassifier(random_state=seed,n_jobs=1,**p)
    elif name=='XGBoost':m=XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=seed,n_jobs=1,**p)
    elif name=='CatBoost':m=CatBoostClassifier(loss_function='Logloss',random_seed=seed,thread_count=1,task_type='CPU',verbose=False,allow_writing_files=False,**p)
    else:raise ValueError(name)
    # Check intended configuration at construction; CatBoost and booster options checked after fitting too.
    eff=m.get_params(deep=True)
    for k,v in params.items():
        if k=='log_skew':continue
        if k=='hidden_arch':actual=eff['hidden_layer_sizes'];expected=tuple(int(i) for i in v.split('x'))
        elif k in ('base_depth','base_leaf'):actual=eff['estimator__'+('max_depth' if k=='base_depth' else 'min_samples_leaf')];expected=v
        else:actual=eff.get(k,'MISSING');expected=v
        if actual!=expected:raise ValueError(f'{name}: ineffective parameter {k}={v}; actual {actual}')
    if name=='LightGBM' and params.get('subsample',1)<1 and params.get('subsample_freq',0)<=0:raise ValueError('LightGBM disabled bagging')
    if name in ('KNN','LogisticRegression','MLP','NaiveBayes'):
        steps=[]
        if name=='LogisticRegression' and log_skew:
            cols=[c for c in x.columns if c not in DEM and x[c].min()>=0 and abs(x[c].skew())>1]
            if cols:steps.append(('log1p',ColumnTransformer([('log',FunctionTransformer(np.log1p),cols)],remainder='passthrough')))
        steps.extend([('scale',StandardScaler()),('clf',m)]);m=Pipeline(steps)
    return m

def fit(name,params,x,y,seed):
    m=make_model(name,params,seed,x)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always');m.fit(x,y)
    warns=[str(v.message) for v in w if isinstance(v.message,ConvergenceWarning)]
    if name=='CatBoost':
        e=m.get_all_params()
        for k,v in params.items():
            if k in e and isinstance(v,(float,int)) and not isinstance(v,bool):
                if not np.isclose(e[k],v,rtol=1e-5,atol=1e-7):raise ValueError(f'CatBoost post-fit parameter mismatch {k}: {e[k]} != {v}')
            elif k in e and e[k]!=v:raise ValueError(f'CatBoost post-fit parameter mismatch {k}')
    return m,warns

def scores(name,params,folds,seed,features=None,per_fold_features=None):
    a=[]; ps=[]; warns=[]
    for i,(tr,ytr,va,yva,idx) in enumerate(folds):
        fs=per_fold_features[i] if per_fold_features is not None else features if features is not None else list(tr.columns)
        m,w=fit(name,params,tr[fs],ytr,seed+i);p=prob(m,va[fs]);a.append(float(roc_auc_score(yva,p)));ps.append((idx,p));warns.extend(w)
    return a,ps,warns
