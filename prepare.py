import pandas as pd,sys,hashlib,json
from pathlib import Path
w=pd.read_excel(sys.argv[1],sheet_name='Table S1',header=2,nrows=1664)
w=w.rename(columns={'sex':'Sex','age':'Age','PCT_plateletcrit':'PCT'})
w['group']=w['Cohort group'].map(dict(Brucellosis='B',Fever='F',Arthritis='J'))
w['Y']=(w.Label=='B').astype(int)
assert (w.Y==(w.group=='B')).all() and w.group.notna().all()
w['cohort']=w.Dataset.map({'Discovery cohort':'Development','Internal validation cohort':'Temporal_test','Development':'Development','Temporal test':'Temporal_test'})
w['research_id']=['R%04d'%i for i in range(1,len(w)+1)]
from features import dic
lab=dic['raw_lab_features']
checks={}
for c,f,n in [('Development','development_896.csv',896),('Temporal_test','temporal_test_768.csv',768)]:
 v=w.loc[w.cohort==c,['research_id','cohort','group','Y','Age','Sex']+lab]
 assert len(v)==n
 v.to_csv(f,index=False);checks[f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
Path('SHA256_checksums.json').write_text(json.dumps(checks))
