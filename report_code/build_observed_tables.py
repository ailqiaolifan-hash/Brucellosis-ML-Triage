#!/usr/bin/env python3
"""Rebuild descriptive tables under the submitted distribution-dependent rule.

Only observed measurements enter these tables. Derived ratios are computed from
valid observed base counts, never from imputed values. Analysis inputs, frozen
IDs, labels and training/validation assignments are never changed.
"""
from pathlib import Path
import json, warnings, shutil
import numpy as np
import pandas as pd
import yaml
from scipy.stats import shapiro, ttest_ind, mannwhitneyu, f_oneway, kruskal, chi2_contingency, fisher_exact

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'formal/analysis/descriptive';OUT.mkdir(parents=True,exist_ok=True)
QA=ROOT/'qa/clinical_documentation';QA.mkdir(parents=True,exist_ok=True)
cfg=yaml.safe_load((ROOT/'formal/input/original_config.yaml').read_text())
labs=cfg['lab_features'];ratios=['NLR','LMR','PLR','SII','SIRI','NMR'];features=['sex_male','age_num']+labs+ratios
d=pd.read_csv(ROOT/'formal/input/cohort_observed.csv',float_precision='round_trip')
original=d.copy(deep=True)
n,l,m,p=[d[c] for c in ['NEUT#','LYMPH#','MONO#','PLT']]
div=lambda a,b:(a/b.where(b>0)).replace([np.inf,-np.inf],np.nan)
derived={'NLR':div(n,l),'LMR':div(l,m),'PLR':div(p,l),'SII':div(p*n,l),'SIRI':div(n*m,l),'NMR':div(n,m)}
ratio_audit=[]
for f,v in derived.items():
    old=d[f];both=old.notna()&v.notna();delta=(old[both]-v[both]).abs()
    ratio_audit.append({'feature':f,'observed_comparable_n':int(both.sum()),'max_abs_delta':float(delta.max()) if len(delta) else None,'missing_mask_differences':int((old.isna()!=v.isna()).sum()),'undefined_or_missing_n':int(v.isna().sum())})
    assert (old.isna()==v.isna()).all() and np.allclose(old[both],v[both],rtol=1e-10,atol=1e-10),f
    d[f]=v
dictionary=pd.read_csv(ROOT/'completed_audit_and_sensitivity/feature_dictionary.csv')
units=dictionary.set_index('feature').unit_reported_in_original_Table1.to_dict()
units.update({'NLR':'ratio','LMR':'ratio','PLR':'ratio','NMR':'ratio','SII':'10^9/L','SIRI':'10^9/L'})
normality_rows=[];test_rows=[]

def bh(p):
    p=np.asarray(p,float);o=np.argsort(p,kind='stable');q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)

def norm(v):
    if len(v)<3:return None,'fewer_than_3_observed_values'
    if np.ptp(v)==0:return None,'constant_values'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');p=float(shapiro(v).pvalue)
    return p,'not_rejected_at_0_05' if p>.05 else 'normality_rejected_at_0_05'

def table(name,groups):
    rows=[]
    for f in features:
        vals=[z[f].dropna().to_numpy() for z in groups.values()]
        tests=[]
        if f!='sex_male':
            tests=[norm(v) for v in vals]
            for (g,z),v,(pv,status) in zip(groups.items(),vals,tests):normality_rows.append({'table':name,'feature':f,'group':g,'observed_n':len(v),'Shapiro_Wilk_p':pv,'normality_status':status})
        allnormal=f!='sex_male' and all(pv is not None and pv>.05 for pv,status in tests)
        r={'feature':f,'unit_original_reported':units.get(f,''),'summary_type':'n (%)' if f=='sex_male' else 'mean ± SD' if allnormal else 'median (Q1-Q3)'}
        for (g,z),v in zip(groups.items(),vals):
            nn=len(v)
            if f=='sex_male':s=f'{int(v.sum())} ({100*v.mean():.2f}%)'
            elif allnormal:s=f'{v.mean():.2f} ± {v.std(ddof=1):.2f}'
            elif nn:
                q1,q2,q3=np.quantile(v,[.25,.5,.75]);dec=3 if max(abs(q1),abs(q2),abs(q3))<.1 else 2;s=f'{q2:.{dec}f} ({q1:.{dec}f}-{q3:.{dec}f})'
            else:s='Not available'
            r.update({g+'_total':len(z),g+'_n':nn,g+'_missing':len(z)-nn,g+'_summary':s})
        if f=='sex_male':
            counts=np.array([[int(v.sum()),int(len(v)-v.sum())] for v in vals]);chi,cp,df,expected=chi2_contingency(counts,correction=False)
            if len(vals)==2 and (expected<5).any():pv=float(fisher_exact(counts).pvalue);test='Fisher exact test, two-sided'
            else:pv=float(cp);test='Pearson chi-square, no continuity correction'
        elif allnormal:
            if len(vals)==2:pv=float(ttest_ind(*vals,equal_var=True,alternative='two-sided').pvalue);test="Student's independent-samples t-test, pooled variance"
            else:pv=float(f_oneway(*vals).pvalue);test='One-way ANOVA'
        elif all(np.ptp(v)==0 for v in vals) and len(set(float(v[0]) for v in vals))==1:pv=1.;test='Identical constant values; descriptive p=1'
        elif len(vals)==2:pv=float(mannwhitneyu(*vals,alternative='two-sided').pvalue);test='Mann-Whitney U, two-sided'
        else:pv=float(kruskal(*vals).pvalue);test='Kruskal-Wallis'
        r.update({'test_used':test,'p_value':pv});rows.append(r)
        test_rows.append({'table':name,'feature':f,'summary_type':r['summary_type'],'test_used':test,'all_groups_Shapiro_p_gt_0_05':allnormal,'p_value':pv})
    t=pd.DataFrame(rows);t['BH_FDR']=bh(t.p_value);t.to_csv(OUT/name,index=False,float_format='%.17g');return t

t1=table('Table1_observed.csv',{'B':d[d.group=='B'],'I':d[d.group!='B']})
t3=table('Table1_three_groups.csv',{g:d[d.group==g] for g in ['B','F','J']})
ts=table('Table1_development_validation_observed.csv',{g:d[d.split==g] for g in ['development','validation']})
pd.DataFrame(normality_rows).to_csv(OUT/'normality_evidence.csv',index=False)
pd.DataFrame(test_rows).to_csv(OUT/'descriptive_test_decisions.csv',index=False)
pd.DataFrame(ratio_audit).to_csv(OUT/'observed_ratio_audit.csv',index=False)

miss=[];panels=[];counts=[]
for scope,x in [('all',d),('development',d[d.split=='development']),('validation',d[d.split=='validation'])]:
    for group,z in [('all',x)]+[(g,x[x.group==g]) for g in ['B','F','J']]:
        for f in features:miss.append({'scope':scope,'group':group,'feature':f,'n':len(z),'missing':int(z[f].isna().sum()),'fraction':float(z[f].isna().mean())})
        panels.append({'scope':scope,'group':group,'n':len(z),'raw_lab_missing_cells':int(z[labs].isna().sum().sum()),'raw_lab_total_cells':len(z)*43,'records_with_any_raw_lab_missing':int(z[labs].isna().any(axis=1).sum()),'all51_missing_cells':int(z[features].isna().sum().sum()),'all51_total_cells':len(z)*51})
    if scope!='all':
        for g in ['B','F','J']:
            z=x[x.group==g];counts.append({'split':scope,'group':g,'n':len(z),'complete_raw43':int(z[labs].notna().all(axis=1).sum()),'complete_all51':int(z[features].notna().all(axis=1).sum())})
pd.DataFrame(miss).to_csv(OUT/'missingness_before_imputation.csv',index=False)
pd.DataFrame(panels).to_csv(OUT/'missingness_panel_summary.csv',index=False)
pd.DataFrame(counts).to_csv(OUT/'complete_case_counts.csv',index=False)
d.groupby(['split','group']).size().rename('n').reset_index().to_csv(OUT/'cohort_counts_long.csv',index=False)

# Pairwise observed-data association is descriptive only and never changes the panel.
for scope,frame in [('all',d),('development',d[d.split=='development']),('validation',d[d.split=='validation'])]:
    observed=frame[features]
    rho=observed.corr(method='spearman')
    present=observed.notna().astype(np.int64)
    pair_n=present.T@present
    rho.reset_index(names='feature').to_csv(OUT/f'observed_spearman_{scope}.csv',index=False,float_format='%.17g')
    pair_n.reset_index(names='feature').to_csv(OUT/f'observed_pairwise_n_{scope}.csv',index=False)
    long=[{'scope':scope,'feature_1':f1,'feature_2':f2,'spearman_rho':rho.loc[f1,f2],'pairwise_n':int(pair_n.loc[f1,f2])}
          for i,f1 in enumerate(features) for f2 in features[i+1:]]
    pd.DataFrame(long).to_csv(OUT/f'observed_correlations_long_{scope}.csv',index=False,float_format='%.17g')

# Mark feature eligibility independently of the old primary six-feature flags.
dictionary=dictionary.drop(columns=['primary_classifier'],errors='ignore');dictionary['candidate_feature']=True;dictionary['final_selected_feature_status']='pending_current_selection';dictionary['unit_display']=dictionary.feature.map(units);dictionary.to_csv(OUT/'feature_dictionary.csv',index=False)
excluded=[]
for col in original.columns:
    if col not in features:excluded.append({'variable':col,'status':'excluded_from_training_selection_and_imputation','reason':'Identifier, source provenance, split, group, outcome or date; not part of frozen51candidatepanel'})
for col in ['Control subgroup','Clinical diagnosis (translated)','ICD-10 / reporting category','Clinical department (translated)','Care setting (inferred)']:excluded.append({'variable':col,'status':'descriptive_only','reason':'Explicitly excluded from modeltraining, featureselection andKNN by updatedprotocol'})
for col in ['CRP','ESR','procalcitonin','occupation','livestock_contact','unpasteurized_dairy','prior_antibiotics','disease_stage']:excluded.append({'variable':col,'status':'not_available_in_frozen_candidate_data','reason':'Not supplied as a verified modelingfield; actual availability or exclusionreason requiresauthor/hospitalconfirmation; highmissingness not assumed'})
pd.DataFrame(excluded).to_csv(OUT/'excluded_variables.csv',index=False)
for name in ['clinical_metadata_counts.csv','control_subgroup_counts.csv','care_setting_counts.csv','department_counts.csv','diagnosis_counts.csv','icd10_counts.csv','removed_records_audit.csv','wbc_tnc_review_flags.csv']:
    if (ROOT/'completed_audit_and_sensitivity'/name).is_file(): shutil.copy2(ROOT/'completed_audit_and_sensitivity'/name,OUT/name)
for name in ['clinical_metadata_availability.csv','care_setting_all_groups.csv','source_clinical_notes.json']:
    if (QA/name).is_file(): shutil.copy2(QA/name,OUT/name)
prior=ROOT/'report_code/reference_builders/analysis/original_submission_missingness_limits.csv'
if prior.is_file(): shutil.copy2(prior,OUT/'original_submission_missingness_limits.csv')
summary={'status':'COMPLETE','source':'unimputed observed frozen1522records','conditional_normality_rule':'Shapiro-Wilk within each compared group; normal branch only when every group p>0.05; otherwise median/IQR and ranktest. Constant data do not qualify as normal.','two_group_normal_test':"Student's t test with pooled variance (originalsubmitted wording)",'three_group_extension':'One-way ANOVA if all3groups qualify; otherwise Kruskal-Wallis. This extension was added for reviewerthreegroupbaseline.','fdr':'BH separately within each51variabletable','normal_branch_features':{name:t.loc[t.summary_type.eq('mean ± SD'),'feature'].tolist() for name,t in [('Table1',t1),('three_groups',t3),('development_validation',ts)]},'ratios':'Recalculated only from observednumerator and positiveobserveddenominator; missing/undefined leftmissing.','original_data_modified':False,'n_features':51,'tables':3,'rows_per_table':51}
(OUT/'descriptive_protocol.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n');print(json.dumps(summary,ensure_ascii=False))
