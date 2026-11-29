"""Adapt verified updated outputs to the original R figure data interface.

No estimator is fitted, no threshold selected, no sample removed, no bootstrap
performed, and no predictions or SHAP values are changed. The adapter only
renames fields, selects documented partitions, and copies immutable inputs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil

import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--main-only',action='store_true',help='Prepare the six main figures while supplementary comparisons are still running; never marks the full figure set complete.')
    args=parser.parse_args()
    root=args.project.resolve(); out=args.output or root/'figure_code/inputs'
    final=root/'formal/analysis/final'
    selection=root/'formal/analysis/selection/full'
    benchmark=root/'ten_model_verified'
    descriptive=root/'formal/analysis/descriptive'
    sources={}

    def source(path):
        path=Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Required updated analysis input absent: {path}')
        sources[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def read(path):
        return pd.read_csv(source(path),float_precision='round_trip')

    def js(path):
        return json.loads(source(path).read_text())

    def write(name, frame):
        frame.to_csv(out/name,index=False,float_format='%.17g')
        back=pd.read_csv(out/name,float_precision='round_trip')
        assert list(back.columns)==list(frame.columns),name
        for c in frame.select_dtypes(include=['number']).columns:
            a,b=frame[c].to_numpy(),back[c].to_numpy()
            assert np.array_equal(a,b,equal_nan=True),(name,c,'numeric serialization changed')

    # Read all required sources before creating a new plotting-input directory.
    audit=js(benchmark/'audit.json'); assert audit['status']=='PASS'
    lock=js(selection/'locked_primary.json')
    assert lock['trials']==100 and lock['single_model_only'] is True
    fs=lock['features']; assert len(fs)==lock['n_features'] and len(set(fs))==len(fs)
    meta=js(final/'shap_metadata.json')
    crossmeta=js(final/'cross_fitted_shap_metadata.json')
    ranking=read(benchmark/'ranking.csv')
    assert ranking.iloc[0].algorithm==lock['algorithm']
    curve=read(selection/'greedy_incremental_auc.csv')
    assert curve.k.tolist()==list(range(1,52))
    assert curve.loc[curve.selected.astype(str).str.lower()=='true','k'].tolist()==[lock['n_features']]
    predictions=read(final/'row_level_predictions.csv')
    primary=read(final/'primary_metrics.csv')
    assert set(primary.split)=={'development_oof','validation'} and len(primary)==2
    assert len(predictions)==1522 and predictions.patient_id.is_unique
    assert (predictions.split.value_counts().to_dict()=={'development_oof':1072,'validation':450})
    assert len(predictions.query('split=="validation"'))==meta['n']
    assert meta['n_features']==len(fs)
    shap=read(final/'validation_shap_long.csv')
    assert len(shap)==450*len(fs) and set(shap.feature)==set(fs)
    crosslong=read(final/'cross_fitted_shap_long.csv')
    crossrank=read(final/'cross_fitted_shap_ranking.csv')
    assert len(crossrank)==51 and len(crosslong)==1072*51
    must_copy=[
        'calibration_points.csv','calibration_summary.csv',
        'subgroup_metrics.csv','prevalence_scenarios.csv',
        'bootstrap_development_oof.csv','bootstrap_validation.csv',
        'bootstrap_calibration_development_oof.csv','bootstrap_calibration_validation.csv',
        'validation_shap_ranking.csv',
    ]
    if not args.main_only:
        must_copy.extend(['baseline_metrics.csv','baseline_validation_predictions.csv',
                          'ablation_metrics.csv','ablation_validation_predictions.csv'])
    copyframes={n:read(final/n) for n in must_copy}
    # Complete-case and paired-ablation outputs must be supplied by analysis.
    display_adaptations=['rename fields only','partition row-level prediction file','append display metadata','all numeric values round-trip checked']
    if not args.main_only:
        cm=read(final/'complete_case_metrics.csv')
        cp=read(final/'complete_case_predictions.csv')
        ab=read(final/'ablation_paired_auc.csv')
        assert {'model','threshold','roc_auc','pr_auc','n','cases','controls'}<=set(cm.columns)
        assert {'model','patient_id','y','probability'}<=set(cp.columns)
        if 'feature' not in ab:
            if 'removed' in ab:ab=ab.rename(columns={'removed':'feature'})
            else:raise AssertionError('Paired ablation needs feature (or removed), no historic contrast parsing')
        assert {'feature','auc_difference','ci_lower','ci_upper'}<=set(ab.columns)
        assert set(ab.feature)==set(fs) and len(ab)==len(fs)
        assert 'difference_direction' in ab.columns,'Paired-ablation sign convention must be explicit.'
        directions=set(ab.difference_direction)
        if directions=={'comparator_or_ablation_minus_primary_on_identical_records'}:
            # Keep the original figure axis (full - ablated) without changing sources.
            for c in ['auc_difference','ci_lower','ci_upper']:
                ab['source_'+c]=ab[c]
            ab['auc_difference']=-ab['source_auc_difference']
            ab['ci_lower']=-ab['source_ci_upper']
            ab['ci_upper']=-ab['source_ci_lower']
            display_adaptations.append('FigureS8 explicitly displays primary-minus-ablated: negate source ablated-minus-primary difference and swap/negate CI endpoints; original source columns retained')
        else:
            assert directions=={'primary_minus_ablated_on_identical_records'},directions
        ab['display_difference_direction']='primary_minus_ablated_on_identical_records'
        assert (ab.ci_lower<=ab.ci_upper).all()
    correlation=read(final/'feature_correlations_spearman_validation.csv')
    assert set(correlation.feature)==set(fs) and set(correlation.columns[1:])==set(fs)
    dca=read(final/'dca_coordinates.csv')
    dca=dca.rename(columns={'source_development_prevalence':'source_prevalence'})
    dca['prior_adjusted']=dca.scenario!='observed_sample'
    assert set(dca.scenario)<=set(['observed_sample','assumed_prevalence'])
    dca['scenario']=dca.scenario.replace({'observed_sample':'observed_validation_sample','assumed_prevalence':'assumed_target_prevalence_prior_shift'})
    missing=read(descriptive/'missingness_before_imputation.csv')
    missing=missing.rename(columns={'scope':'split','fraction':'missing_fraction'})
    ten=read(benchmark/'ten_model_oof.csv')
    folds=read(benchmark/'fold_metrics.csv')
    out.mkdir(parents=True,exist_ok=True)
    runmeta={
        'algorithm':lock['algorithm'],'n_features':len(fs),'n_candidates':51,
        'threshold':lock['threshold'],'mean_15fold_auc':lock['mean_15fold_auc'],
        'development_n':1072,'validation_n':450,'cohort_unit':'records',
        'shap_scale':meta['scale'],'shap_method':meta['method'],
        'candidate_shap_scale':crossmeta['scale'],'candidate_shap_method':crossmeta['method'],
        'development_oof_role':lock.get('scope','fixed-specification postselection repeated CV'),
        'bootstrap_replicates':1000,'selected_algorithm_rule':'five_outer_fold_mean_auc',
    }
    write('run_metadata.csv',pd.DataFrame([{'key':k,'value':str(v)} for k,v in runmeta.items()]))
    write('locked_features.csv',pd.DataFrame({'feature':fs,'order':range(1,len(fs)+1)}))
    primary['model']='primary_selected'
    primary['mean_15fold_auc']=lock['mean_15fold_auc']
    write('primary_metrics.csv',primary)
    write('row_level_predictions.csv',predictions)
    write('test_predictions.csv',predictions.query('split=="validation"').copy())
    write('development_oof.csv',predictions.query('split=="development_oof"').copy())
    ranking=ranking.rename(columns={'mean_outer_roc_auc':'mean_cv_roc_auc','sd_outer_roc_auc':'sd_cv_roc_auc','se_outer_roc_auc':'se_cv_roc_auc','pooled_oof_roc_auc':'pooled_oof_auc'})
    write('algorithm_ranking.csv',ranking)
    write('algorithm_fold_metrics.csv',folds)
    write('ten_model_oof.csv',ten)
    curve=curve.rename(columns={'selected':'one_se_selected'})
    write('greedy_incremental_auc.csv',curve)
    write('cross_fitted_shap_long.csv',crosslong)
    write('cross_fitted_shap_ranking.csv',crossrank)
    shap=shap.rename(columns={'value':'feature_value'})
    write('validation_shap_long.csv',shap)
    write('dca_coordinates.csv',dca)
    write('missingness_before_imputation.csv',missing)
    if not args.main_only:
        write('complete_case_metrics.csv',cm)
        write('complete_case_predictions.csv',cp)
        write('ablation_paired_auc.csv',ab)
    write('feature_correlations_spearman.csv',correlation)
    for name,frame in copyframes.items():write(name,frame)
    # Exact sources, including data partitions and immutable model choice, remain auditable.
    manifest={'status':'MAIN_ONLY_PREPARED' if args.main_only else 'PREPARED','run':'brucellosis_1522_complete','sources':sources,
              'source_lock':str((selection/'locked_primary.json').relative_to(root)),
              'adaptations':display_adaptations,
              'no_fitting_or_bootstrap':True,
              'input_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.csv'))},
              'metadata':runmeta}
    (out/'figure_input_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (root/'qa').mkdir(exist_ok=True)
    (root/'qa/figure_input_adapter.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(f'Prepared {len(manifest["input_files"])} current-run figure inputs at {out}')


if __name__=='__main__':
    main()
