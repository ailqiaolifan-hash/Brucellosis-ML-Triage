from common import *
assert len(d)==896 and d.Y.sum()==224 and d.research_id.is_unique
assert len(d)==896 and d.research_id.is_unique and d.cohort.eq("Development").all()
foldtable(d,sp[:5]).drop(columns=["research_id"]).to_csv("folds.csv",index_label="row_zero_based")
pd.DataFrame([fill(d.iloc[i]) for i,j in sp[:5]]).to_csv("fill.csv",index=False)
dump(model("LGB",fixed["LGB"]).get_params(),"config.json")
data=cv(d,sp[:5],G)
def calc(ff):
 start=time.monotonic();v=evaluate('LGB',fixed['LGB'],data,[G.index(f) for f in ff]);sd=np.std(v,ddof=1)
 return dict(k=len(ff),added=ff[-1],features='|'.join(ff),**{'auc'+str(i+1):u for i,u in enumerate(v)},mean=np.mean(v),sd=sd,se=sd/np.sqrt(5),seconds=time.monotonic()-start)
if __name__=='__main__':
 with ProcessPoolExecutor(6) as ex:
  for pool in [F,G]:
   path=[];allrows=[];ff=[];name='selection/'+str(len(pool))
   while len(ff)<len(pool):
    rows=list(ex.map(calc,[ff+[i] for i in pool if i not in ff]));allrows+=rows
    best=max(rows,key=lambda r:r['mean']);path.append(best);ff.append(best['added']);print(len(pool),len(ff),ff[-1],best['mean'],flush=True)
   v=pd.DataFrame(path);b=v.loc[v['mean'].idxmax()];v['cut']=b['mean']-b.se;v['pass']=v['mean']>=v.cut
   v.to_csv(name+'.csv',index=False);pd.DataFrame(allrows).to_csv(name+'_all.csv',index=False)
   dump(dict(peak=b.k,maximum=b['mean'],se=b.se,cut=v.cut[0],selected=v[v['pass']].iloc[0].features.split('|')),name+'.json')
