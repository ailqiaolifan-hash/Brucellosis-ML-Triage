from develop import *
import lightgbm as lgb
if __name__=='__main__':
 ff=load('models/seven.json')['features']
 sets={'dropSex':[f for f in ff if f!='Sex'],'dropBoth':[f for f in ff if f not in ['Age','Sex']]}
 with ProcessPoolExecutor(2) as ex:rows=list(ex.map(train,sets.items()))
 t=pd.read_csv(I/'temporal_test_768.csv')
 for n,fs in sets.items():
  a=load('models/'+n+'.json')
  x=derive(t[raw].fillna(fill(d)))[fs];r=lgb.Booster(model_file='models/'+n+'.txt').predict(x.values)
  p=apply(r,a['ab']) if a['use_platt'] else r
  pd.DataFrame(dict(Y=t.Y,prob=p,pred=(p>=a['cut']).astype(int))).to_csv('predictions/'+n+'_test.csv',index=False)
