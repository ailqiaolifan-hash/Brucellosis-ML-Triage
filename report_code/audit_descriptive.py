#!/usr/bin/env python3
"""Independent observed-data, Table 1, missingness and metadata audit; no fitting."""
from pathlib import Path
import json, hashlib, warnings
import numpy as np
import pandas as pd
import openpyxl
import yaml
from scipy.stats import mannwhitneyu, kruskal, chi2_contingency, shapiro

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'qa' / 'clinical_documentation'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'completed_audit_and_sensitivity'
CFG = yaml.safe_load((ROOT/'formal/input/original_config.yaml').read_text())
LAB = CFG['lab_features']
RATIOS = ['NLR','LMR','PLR','SII','SIRI','NMR']
FEATURES = ['sex_male','age_num'] + LAB + RATIOS
x = pd.read_csv(ROOT/'formal/input/cohort_observed.csv', float_precision='round_trip')
meta = pd.read_csv(ROOT/'formal/input/clinical_metadata.csv', keep_default_na=False)
checks=[]

def check(ok, name, detail=None):
    checks.append({'check':name,'pass':bool(ok),'detail':detail})

def bh(p):
    p=np.asarray(p,float);o=np.argsort(p,kind='stable');q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)

def summary(v,f):
    v=v.dropna()
    if not len(v):return ''
    if f=='sex_male':return f'{int(v.sum())} ({100*v.mean():.2f}%)'
    a,b,c=v.quantile([.25,.5,.75]);n=3 if max(abs(a),abs(b),abs(c))<.1 else 2
    return f'{b:.{n}f} ({a:.{n}f}-{c:.{n}f})'

check(len(x)==1522 and x.patient_id.is_unique,'1522 unique record IDs')
check(x.groupby('group').size().to_dict()=={'B':469,'F':421,'J':632},'B F J totals')
check(x.split.value_counts().to_dict()=={'development':1072,'validation':450},'frozen development validation totals')
check((x.age_num>=18).all(),'all records adult')
check(x[['age_num','sex_male']].notna().all().all(),'complete demographics')
check(len(LAB)==43 and len(FEATURES)==51 and len(set(FEATURES))==51,'43 raw labs and 51 candidates')
check(meta.patient_id.is_unique and set(meta.patient_id)==set(x.patient_id),'metadata one to one coverage')
clinical_cols=['Control subgroup','Clinical diagnosis (translated)','ICD-10 / reporting category','Clinical department (translated)','Care setting (inferred)']
check(not set(clinical_cols)&set(FEATURES),'clinical metadata excluded from candidate panel')

# Verify all observed input cells against the actual current, already-cleaned workbook.
wb=openpyxl.load_workbook(ROOT/'source_workbook.xlsx',read_only=True,data_only=True)
maps={'sex_male':'sex','age_num':'age','RBC_blood':'RBC','WBC_blood':'WBC'}
matches=0;maxerr=0.;mask_changes=0;value_changes=0
for sheet,part,n in [('Table S1','development',1072),('Table S2','validation',450)]:
    rows=list(wb[sheet].iter_rows(values_only=True));h=list(rows[1]);sheetdata=pd.DataFrame(rows[2:],columns=h)
    sheetdata=sheetdata.loc[sheetdata['No.'].notna()].set_index('No.')
    check(len(sheetdata)==n and sheetdata.index.is_unique,sheet+' row count and original numbering unique')
    m=meta.query('source_sheet==@sheet').set_index('patient_id')
    check(set(m['No.'].astype(int))==set(sheetdata.index.astype(int)),sheet+' original No matches source')
    if sheet=='Table S1':check(not {680,714,828}&set(sheetdata.index.astype(int)),'three deleted records already absent in source workbook')
    dd=x.loc[x.split==part].set_index('patient_id')
    for f in FEATURES:
        sv=pd.to_numeric(sheetdata.loc[m.loc[dd.index,'No.'],maps.get(f,f)],errors='coerce').to_numpy(dtype=float)
        cv=dd[f].to_numpy(dtype=float);both=np.isfinite(sv)&np.isfinite(cv)
        mask_changes+=int(np.sum(np.isnan(sv)!=np.isnan(cv)))
        delta=np.abs(sv[both]-cv[both]);maxerr=max(maxerr,float(delta.max()) if len(delta) else 0.)
        value_changes+=int(np.sum(~np.isclose(sv[both],cv[both],rtol=1e-12,atol=1e-10)))
        matches+=int(both.sum())
check(mask_changes==0,'all51 missing masks match supplied workbook',mask_changes)
check(value_changes==0,'all51 observed values match supplied workbook',{'max_abs_error':maxerr,'compared_cells':matches})
check(not {961,1014,1161}&set(x.candidate_No.astype(int)),'three candidate IDs absent without repeated deletion')

# Existing Table1 values and tests are rebuilt from observed values only.
table_specs=[('Table1_observed.csv',{'B':x[x.group=='B'],'I':x[x.group!='B']}),
 ('Table1_three_groups.csv',{g:x[x.group==g] for g in ['B','F','J']}),
 ('Table1_development_validation_observed.csv',{s:x[x.split==s] for s in ['development','validation']})]
table_results=[]
for name,groups in table_specs:
    saved=pd.read_csv(SOURCE/name).set_index('feature');pvalues=[];errors=[]
    check(set(saved.index)==set(FEATURES) and saved.index.is_unique,name+' exact51 features')
    for f in FEATURES:
        vals=[]
        for g,d in groups.items():
            v=d[f].dropna();vals.append(v.to_numpy())
            for suffix,actual in [('_total',len(d)),('_n',len(v)),('_missing',len(d)-len(v)),('_summary',summary(v,f))]:
                if saved.loc[f,g+suffix]!=actual:errors.append({'feature':f,'field':g+suffix,'expected':actual,'saved':str(saved.loc[f,g+suffix])})
        try:
            if f=='sex_male':pv=chi2_contingency([[int(v.sum()),int(len(v)-v.sum())] for v in vals],correction=False)[1]
            elif len(vals)==2:pv=mannwhitneyu(*vals,alternative='two-sided').pvalue
            else:pv=kruskal(*vals).pvalue
        except ValueError:pv=1.
        pvalues.append(pv)
        if not np.isclose(pv,saved.loc[f,'p_value'],rtol=1e-10,atol=1e-13):errors.append({'feature':f,'field':'p_value','expected':pv,'saved':saved.loc[f,'p_value']})
    q=bh(pvalues)
    check(np.allclose(q,saved.loc[FEATURES,'BH_FDR'],rtol=1e-10,atol=1e-13),name+' BH FDR recomputed')
    check(not errors,name+' allobserved summaries counts and tests',errors[:10])
    table_results.append({'file':name,'rows':len(saved),'errors':len(errors),'continuous_summary':'median (Q1-Q3)','continuous_test':'Mann-Whitney U' if len(groups)==2 else 'Kruskal-Wallis','categorical_test':'Pearson chi-square without continuity correction','fdr':'BH over51variables'})

# Missingness audit counts raw labs separately from derived undefined cells.
missing=[];missing_summary=[]
for scope,d in [('all',x),('development',x[x.split=='development']),('validation',x[x.split=='validation'])]:
    for group,z in [('all',d)]+[(g,d[d.group==g]) for g in ['B','F','J']]:
        missing_summary.append({'scope':scope,'group':group,'n':len(z),'raw_lab_cells':len(z)*43,'raw_lab_missing_cells':int(z[LAB].isna().sum().sum()),'records_with_any_raw_lab_missing':int(z[LAB].isna().any(axis=1).sum()),'all51_missing_cells':int(z[FEATURES].isna().sum().sum()),'complete_raw43_records':int(z[LAB].notna().all(axis=1).sum())})
        for f in FEATURES:missing.append({'scope':scope,'group':group,'feature':f,'n':len(z),'missing':int(z[f].isna().sum()),'fraction':float(z[f].isna().mean())})
mr=pd.DataFrame(missing);old=pd.read_csv(SOURCE/'missingness_before_imputation.csv');keys=['scope','group','feature'];j=mr.merge(old,on=keys,suffixes=('_new','_saved'),validate='one_to_one')
check(len(j)==612 and (j.n_new==j.n_saved).all() and (j.missing_new==j.missing_saved).all() and np.allclose(j.fraction_new,j.fraction_saved,atol=1e-12),'all612 missingness entries reproduced')
pd.DataFrame(missing_summary).to_csv(OUT/'missingness_panel_summary.csv',index=False)

normality=[]
for f in [f for f in FEATURES if f!='sex_male']:
    row={'feature':f}
    for group,z in [('B',x[x.group=='B']),('I',x[x.group!='B'])]:
        v=z[f].dropna().to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');sp=float(shapiro(v).pvalue) if len(v)>=3 and np.ptp(v)>0 else np.nan
        row[group+'_shapiro_p']=sp
    row['both_groups_p_gt_0_05']=bool(row['B_shapiro_p']>.05 and row['I_shapiro_p']>.05);normality.append(row)
pd.DataFrame(normality).to_csv(OUT/'normality_descriptive_audit.csv',index=False)

availability=[];care=[]
for g in ['B','F','J']:
    z=meta[meta.group==g]
    for f in clinical_cols:
        u=z[f].astype(str).str.strip().isin(['','Not available','Unknown','nan','None'])
        availability.append({'group':g,'field':f,'n':len(z),'available_description_n':int((~u).sum()),'unavailable_or_unknown_n':int(u.sum()),'meaning':'ICD is retrospective candidate; care setting is inferred; not verified diagnostic evidence'})
    for c,n in z['Care setting (inferred)'].value_counts(dropna=False).items():care.append({'group':g,'category':c,'n':int(n)})
pd.DataFrame(availability).to_csv(OUT/'clinical_metadata_availability.csv',index=False)
pd.DataFrame(care).to_csv(OUT/'care_setting_all_groups.csv',index=False)
notes=[{'item':r[0],'description':r[1]} for r in list(wb['Clinical notes'].iter_rows(values_only=True))[1:] if r[0]]
(OUT/'source_clinical_notes.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2)+'\n')

w=x[['WBC_blood','TNC-N']].dropna();wd=(w.WBC_blood-w['TNC-N']).abs();wbc={'comparable_pairs':len(w),'different_pairs_tolerance_1e_9':int((wd>1e-9).sum()),'max_absolute_difference':float(wd.max()),'values_overwritten':False}
report={'status':'PASS' if all(c['pass'] for c in checks) else 'FAIL','records':len(x),'development':1072,'validation':450,'case_fraction':469/1522,'raw43_missing_cells':int(x[LAB].isna().sum().sum()),'all51_missing_cells':int(x[FEATURES].isna().sum().sum()),'records_with_any_raw43_missing':int(x[LAB].isna().any(axis=1).sum()),'age_min':float(x.age_num.min()),'age_max':float(x.age_num.max()),'source_workbook_sha256':hashlib.sha256((ROOT/'source_workbook.xlsx').read_bytes()).hexdigest(),'table_methods':table_results,'normality_bothgroups_over_005':[r['feature'] for r in normality if r['both_groups_p_gt_0_05']],'wbc_tnc':wbc,'clinical_metadata_caveats':['All469case clinicaldiagnosis/department/caresetting unavailable in suppliedlinkage.','ControlICD classifications are retrospectivecandidatecodes, not verifiedhospitalcoding.','Care setting is inferred fromorderingdepartment;4controls unknown.','Workbookclinicalnotes report unresolvedidentity/labelreview and11same-specimenconflicts. Thisaudit preservesallfrozenrecords and doesnot independentlyverify identities.','Original1899record preimputationmask remainsunavailable; cannotinfermissingness fromfilledtables.'],'checks':checks,'original_analysis_data_modified':False}
(OUT/'descriptive_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:report[k] for k in ['status','records','raw43_missing_cells','all51_missing_cells','records_with_any_raw43_missing','normality_bothgroups_over_005']},ensure_ascii=False))
if report['status']!='PASS':raise SystemExit(1)
