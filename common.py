import os,sys,time,json,hashlib,warnings
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as auc,average_precision_score as ap,roc_curve
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit,logit
from scipy.stats import rankdata
from scipy.optimize import root
import optuna,joblib,sqlite3
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn import set_config
set_config(assume_finite=True)
warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
optuna.logging.set_verbosity(optuna.logging.WARNING)
fixed={'XGB':dict(max_depth=3,n_estimators=40,learning_rate=.1,max_bin=64,min_child_weight=3,reg_lambda=2),'LGB':dict(n_estimators=40,num_leaves=7,max_depth=3,learning_rate=.1,max_bin=63),'GB':dict(n_estimators=25,max_depth=2,learning_rate=.14,max_features='sqrt'),'Ada':dict(n_estimators=25,depth=1,learning_rate=.5),'RF':dict(n_estimators=32,max_depth=6,min_samples_leaf=4),'LR':dict(C=.3),'KNN':dict(n_neighbors=35),'NB':dict(var_smoothing=1e-9),'DT':dict(max_depth=4,min_samples_leaf=8),'MLP':dict(hidden=12,alpha=.03,learning_rate_init=.01)}
def model(a,p):
 p=p.copy();s=dict(random_state=42)
 if a=='LR':return LogisticRegression(solver='lbfgs',max_iter=600,**p)
 if a=='KNN':return KNeighborsClassifier(algorithm='brute',n_jobs=1,**p)
 if a=='NB':return GaussianNB(**p)
 if a=='DT':return DecisionTreeClassifier(**s,**p)
 if a=='RF':return RandomForestClassifier(n_jobs=1,**s,**p)
 if a=='Ada':return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=p.pop('depth')),**s,**p)
 if a=='GB':return GradientBoostingClassifier(**s,**p)
 if a=='MLP':return MLPClassifier(hidden_layer_sizes=(p.pop('hidden'),),max_iter=160,early_stopping=True,n_iter_no_change=12,**s,**p)
 if a=='LGB':return LGBMClassifier(verbosity=-1,n_jobs=1,force_col_wise=True,deterministic=True,subsample_freq=1,**s,**p)
 if a=='XGB':return XGBClassifier(tree_method='hist',n_jobs=1,verbosity=0,**s,**p)
def space(t,a,wide):
 I=t.suggest_int;U=t.suggest_float;C=t.suggest_categorical
 def log(k,l,h):return U(k,l,h,log=True)
 if a=='LR':return dict(C=log('C',.0001,100))
 if a=='KNN':return dict(n_neighbors=I('n_neighbors',3,105,step=2),p=C('p',[1,2]),weights=C('weights',['uniform','distance']))
 if a=='NB':return dict(var_smoothing=log('var_smoothing',1e-13,1e-2))
 if a=='MLP':return dict(hidden=C('hidden',[8,16,32,48,64]),alpha=log('alpha',1e-5,2),learning_rate_init=log('learning_rate_init',.0005,.04),activation=C('activation',['relu','tanh']))
 if a in ['RF','DT']:
  p=dict(max_depth=I('max_depth',2,18),min_samples_leaf=I('min_samples_leaf',1,40),criterion=C('criterion',['gini','entropy']))
  if a=='RF':p.update(n_estimators=I('n_estimators',40,140,step=20),max_features=U('max_features',.1,.5))
  return p
 if a=='Ada':return dict(n_estimators=I('n_estimators',20,100,step=10),depth=I('depth',1,3),learning_rate=log('learning_rate',.05,1.5))
 p=dict(n_estimators=I('n_estimators',20,300 if wide else 120 if a!='GB' else 80,step=10),learning_rate=log('learning_rate',.012 if wide else .03,.35),max_depth=I('max_depth',1,4 if a=='GB' else 7 if wide else 5),subsample=U('subsample',.55,1))
 if a=='GB':p.update(min_samples_leaf=I('min_samples_leaf',3,45),max_features=U('max_features',.12,.55))
 else:
  p.update(colsample_bytree=U('colsample_bytree',.45,1),reg_alpha=log('reg_alpha',1e-5,5),reg_lambda=log('reg_lambda',.01,30),max_bin=C('max_bin',[32,64,128,256]))
  if a=='XGB':p.update(min_child_weight=log('min_child_weight',.5,20),gamma=U('gamma',0,3))
  else:p.update(num_leaves=I('num_leaves',4,40),min_child_samples=I('min_child_samples',5,65))
 return p
I=Path(os.environ['DATA'])
def load(f):return json.loads(Path(f).read_text())
def dump(obj,f):Path(f).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item()))
from features import dic
labs=dic['raw_lab_features'];raw=labs+['Age','Sex']
F=dic['pre_specified_historical_44_candidates'];G=dic['alternate_development_missingness_leq30_candidates']
d=pd.read_csv(I/'development_896.csv');y=d.Y.values
def folds(df,seed=42,n=5):return list(StratifiedKFold(n,shuffle=True,random_state=seed).split(df,df.group))
def fill(df):
 m=df[raw].median();m['Sex']=df.Sex.mode()[0];return m
def derive(x):
 x=x.copy();n,l,m,p=[x[c] for c in ['NEUT#','LYMPH#','MONO#','PLT']]
 assert (l>0).all() and (m>0).all()
 x['NLR']=n/l;x['LMR']=l/m;x['PLR']=p/l;x['SII']=p*n/l;x['SIRI']=n*m/l;x['NMR']=n/m
 return x
def prep(tr,va,features,scale=False):
 med=fill(tr)
 def xp(df):return derive(df[raw].fillna(med))[features].to_numpy(float)
 x,z=xp(tr),xp(va)
 if scale:
  sc=StandardScaler().fit(x);x=sc.transform(x);z=sc.transform(z)
 assert np.isfinite(x).all() and np.isfinite(z).all()
 return x,tr.Y.values,z
def cv(df,sp,features,scale=False):
 return [(*prep(df.iloc[i],df.iloc[j],features,scale),df.Y.values[j]) for i,j in sp]
def predict(a,p,x,y,z):
 return model(a,p).fit(x,y).predict_proba(z)[:,1].astype(float)
def evaluate(a,p,data,idx=None):
 return [auc(b,predict(a,p,x if idx is None else x[:,idx],u,z if idx is None else z[:,idx])) for x,u,z,b in data]
def foldtable(df,sp):
 out=pd.DataFrame({'research_id':df.research_id})
 for i,(_,j) in enumerate(sp):out.loc[j,'repeat'+str(i//5+1)]=i%5+1
 return out
seeds=[42,142,242];sp=sum([folds(d,i) for i in seeds],[])
