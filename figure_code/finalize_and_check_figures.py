"""Check the R exports and restore original fractional-point PDF page sizes.

This does not draw figures. It retains the R vector content, adjusts only PDF
page geometry, and renders small PDF previews for human inspection.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import fitz
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader,PdfWriter

from verify_supplementary_inputs import verify as verify_supplementary

DIMENSIONS={
    'Figure1':(537.12,264.96),
    'Figure2':(418.814,194.663),
    'Figure3':(342.787,301.395),
    'Figure4':(408.211,339.13),
    'Figure5':(369.592,163.323),
    'Figure6':(249.425,210.345),
    'FigureS1_missingness':(360,530),
    'FigureS2_baselines':(540,235),
    'FigureS3_subgroups':(600,300),
    'FigureS4_prevalence':(450,205),
    'FigureS5_target_dca_low_thresholds':(540,365),
    'FigureS6_complete_cases':(590,175),
    'FigureS7_correlation':(360,365),
    'FigureS8_ablation':(360,250),
}


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('figure_directory',type=Path)
    ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--qa',type=Path,required=True)
    ap.add_argument('--dpi',type=int,default=600)
    ap.add_argument('--saved-inputs-only',action='store_true',help='Validate archived plotting inputs without requiring the original full analysis source tree.')
    a=ap.parse_args()
    a.qa.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.inputs/'figure_input_manifest.json').read_text())
    assert manifest['status']=='PREPARED','A partial input bundle cannot finalize all figures.'
    for n,sha in manifest['input_files'].items():assert digest(a.inputs/n)==sha,n
    if not a.saved_inputs_only:
        project=a.inputs.parent.parent
        for n,sha in manifest['sources'].items():assert digest(project/n)==sha,('analysis source changed',n)
    supplementary=verify_supplementary(a.inputs)
    assert len(supplementary)==8 and all(v['passed'] for v in supplementary.values())
    (a.qa/'figure_supplementary_numeric_QA.json').write_text(json.dumps({'status':'PASS','figures':supplementary},ensure_ascii=False,indent=2)+'\n')
    records={}
    for name,(w,h) in DIMENSIONS.items():
        pdf=a.figure_directory/(name+'.pdf')
        reader=PdfReader(pdf)
        assert len(reader.pages)==1,name
        page=reader.pages[0]; before=[float(page.mediabox.width),float(page.mediabox.height)]
        if max(abs(before[0]-w),abs(before[1]-h))>=1e-5:
            page.scale_to(w,h)
            writer=PdfWriter();writer.add_page(page)
            writer.add_metadata({'/Creator':'R grid and Cairo','/Producer':'R vector output; original fractional MediaBox restored'})
            tmp=pdf.with_suffix('.tmp.pdf')
            with tmp.open('wb') as f:writer.write(f)
            tmp.replace(pdf)
        doc=fitz.open(pdf)
        assert abs(doc[0].rect.width-w)<1e-4 and abs(doc[0].rect.height-h)<1e-4,name
        fonts=[x[3] for x in doc[0].get_fonts(full=True)]
        assert any('SourceFigureArial' in f for f in fonts),(name,fonts)
        preview=a.qa/(name.lower()+'_preview.png')
        doc[0].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(preview)
        fulltext=doc[0].get_text()
        assert not any(s in fulltext for s in ['Wide92','wide92','1,525','1525']),name
        formats={}
        for ext in ['png','tiff']:
            path=a.figure_directory/(name+'.'+ext)
            with Image.open(path) as im:
                expected=(int(w/72*a.dpi),int(h/72*a.dpi))
                assert im.size==expected,(name,ext,im.size,expected)
                resolution=[float(v) for v in im.info.get('dpi',[])]
                # PNG stores integer pixels/metre. A one-unit quantization is
                # 0.0254 dpi; TIFF can store the exact requested resolution.
                assert len(resolution)==2 and max(abs(v-a.dpi) for v in resolution)<.026,(name,resolution)
                formats[ext]={'pixels':list(im.size),'dpi':resolution,'sha256':digest(path)}
        records[name]={'original_points':[w,h],'cairo_points':before,'pdf_fonts':fonts,'pdf_sha256':digest(pdf),'formats':formats,'preview':str(preview),'visual_review':'pending'}
    # Verify actual rendered point coordinates, ordering and raw-unit values.
    src=pd.read_csv(a.inputs/'validation_shap_long.csv',float_precision='round_trip')
    plotted=pd.read_csv(a.figure_directory/'shap_render_coordinates.csv',float_precision='round_trip')
    key=['patient_id','feature'];assert not src.duplicated(key).any() and not plotted.duplicated(key).any()
    check=src.merge(plotted,on=key,validate='one_to_one',suffixes=('_source','_render'))
    assert len(check)==len(src)==len(plotted)
    for col in ['shap_value','feature_value','base_value']:
        # R write.csv retains approximately 15 digits; no display x transformation occurs.
        assert np.allclose(check[col+'_source'],check[col+'_render'],rtol=1e-14,atol=1e-14),(col,'render value changed')
    ordered=src.assign(abs_shap=src.shap_value.abs()).groupby('feature').abs_shap.mean().sort_values(ascending=False).index.tolist()
    render_order=plotted[['feature','rank']].drop_duplicates().sort_values('rank').feature.tolist()
    assert ordered==render_order
    assert plotted.display_color.between(0,1).all()
    counts={}
    for name in ['R_plot_numeric_QA.csv','R_additional_numeric_QA.csv']:
        rows=list(csv.DictReader((a.figure_directory/name).open()))
        assert all(r['passed'].lower()=='true' for r in rows),name
        counts[name]=len(rows)
    qa={'status':'NUMERICAL_AND_EXPORT_PASS_VISUAL_PENDING','renderer':'R grid and Cairo','input_manifest_sha256':digest(a.inputs/'figure_input_manifest.json'),'run':manifest['run'],'main_figures':6,'supplementary_figures':8,'formats_per_figure':['pdf','png','tiff'],'figures':records,'numeric_checks':counts,'supplementary_numeric_checks':supplementary,'analysis_source_hashes_unchanged':None if a.saved_inputs_only else True,'source_verification':'archived_plotting_input_hashes_and_numeric_checks' if a.saved_inputs_only else 'original_analysis_and_archived_plotting_input_hashes_and_numeric_checks','shap_points':len(plotted),'shap_raw_x_and_feature_values_unchanged':True,'shap_order_equals_mean_absolute_value':True,'no_training_or_selection_in_plotting':True}
    (a.qa/'figure_export_and_numeric_QA.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2)+'\n')
    print(f'{len(records)} R figures / {3*len(records)} exports verified; {len(plotted)} SHAP points checked. Manual review pending.')


if __name__=='__main__':main()
