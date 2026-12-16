"""Offline research scoring for the frozen seven-predictor model."""
import json,sys
import numpy as np,pandas as pd,lightgbm as lgb
from scipy.special import expit,logit
from pathlib import Path
def predict(df):
 root=Path(sys.argv[3] if len(sys.argv)>3 else 'models')
 a=json.loads((root/'seven.json').read_text());med=json.loads((root/'design.json').read_text())['fill']
 z=df[['Age','GGT','PLT','NEUT#','LYMPH#','EO%','Sex','MicroR']].apply(pd.to_numeric,errors='raise').astype(float)
 if (z.isna().all(axis=1)).any() or not z.Sex.dropna().isin([0,1]).all():raise ValueError('Invalid record or sex encoding')
 z=z.fillna(med)
 if not np.isfinite(z.values).all() or (z<0).any().any() or (z['LYMPH#']<=0).any() or (z.Age<18).any() or (z[['EO%','MicroR']]>100).any().any():raise ValueError('Invalid laboratory input or age')
 z['SII']=z.PLT*z['NEUT#']/z['LYMPH#']
 m=lgb.Booster(model_file=str(root/'seven.txt'))
 r=m.predict(z[a['features']].values,num_threads=1)
 q=expit(a['ab'][0]+a['ab'][1]*logit(r.clip(1e-7,1-1e-7)))
 return pd.DataFrame(dict(raw=r,prob=q,pred=(q>=a['cut']).astype(int)))
if __name__=='__main__':predict(pd.read_csv(sys.argv[1])).to_csv(sys.argv[2],index=False,mode='x')
