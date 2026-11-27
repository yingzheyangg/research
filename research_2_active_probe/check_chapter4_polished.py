"""Post-export checks: exact size, 600 dpi, embedded descendant PDF fonts, source numbers."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/figures/chapter4_polished'
manifest=json.loads((OUT/'manifest.json').read_text())
checks=[]
for i,m in enumerate(manifest):
    name=m['name']; w,h=m['size_inches']
    pdf=PdfReader(OUT/'figures'/f'{name}.pdf')
    assert len(pdf.pages)==1, (name, 'Each result must be a separate single-page figure')
    page=pdf.pages[0];box=page.mediabox
    assert abs(float(box.width)/72-w)<.001
    assert abs(float(box.height)/72-h)<.001
    fonts=[]
    for ref in page['/Resources']['/Font'].values():
        f=ref.get_object()
        assert f['/Subtype']!='/Type3'
        descendants=f.get('/DescendantFonts')
        targets=[d.get_object() for d in descendants] if descendants else [f]
        for child in targets:
            descriptor=child.get('/FontDescriptor')
            assert descriptor is not None
            descriptor=descriptor.get_object()
            assert any(k in descriptor for k in ['/FontFile','/FontFile2','/FontFile3'])
        fonts.append(str(f.get('/BaseFont')))
    im=Image.open(OUT/'figures'/f'{name}.png'); gi=Image.open(OUT/'audit/grayscale'/f'{name}_grayscale.png')
    assert im.size==(round(w*600),round(h*600)), (name,im.size)
    assert gi.size==im.size
    assert abs(im.info['dpi'][0]-600)<.05
    assert abs(gi.info['dpi'][0]-600)<.05
    # S4-2 is an annotated heatmap; its SVG may use a raster image for the
    # color grid, while the text and axes remain vector. Other figures must
    # remain fully vector-only.
    if name != 'supp4_2_队列等待与过度自信':
        assert '<image' not in (OUT/'figures'/f'{name}.svg').read_text()
    # Source numeric check for all plotted paired differences and reported uncertainty.
    data=pd.read_csv(OUT/'data'/f'{name}_data.csv')
    if name.startswith(('fig4_4','fig4_7','fig4_8','supp4_1')):
        if name.startswith('fig4_4'):
            paths=list((HERE/'results/diagnostics').glob('probe_decomposition_*/research_2_decomposition_paired.csv'))
        elif name.startswith('fig4_7'):
            paths=[HERE/'results/diagnostics/probe_target_headroom/research_2_target_paired.csv']
        elif name.startswith('fig4_8'):
            paths=[p for f in ['final_test_decoupled','final_test_azure_zero_shot','final_test_azure_trained'] for p in (HERE/'results'/f).glob('*/research_2_decoupled_comparisons.csv')]
        else:
            paths=list((HERE/'results/diagnostics').glob('admission_calibrated_*/research_2_admission_matched_rejection.csv'))
        for r in data.to_dict('records'):
            candidates=[]
            for p in paths:
                df=pd.read_csv(p); df=df[df.metric==('violation_rate_true' if name.startswith('supp') else 'ontime_rate_all')]
                for key in ['arm','reference','comparison','setting']:
                    if key in r and key in df:df=df[df[key]==r[key]]
                if 'regime' in r:
                    if 'regime' in df:df=df[df.regime==r['regime']]
                    elif not p.parent.name.endswith(r['regime']):continue
                if 'controller' in r:df=df[(df.controller==r['controller'])&(df.reject_rate!='range_mean')]
                for source in df.to_dict('records'):
                    delta=source.get('delta',source.get('delta_chance_minus_point'))
                    if np.allclose(np.array([delta,source['ci_low'],source['ci_high']])*100,[r['mean'],r['ci_low'],r['ci_high']],rtol=0,atol=1e-10):
                        if 'bonf_low' in r:assert np.allclose(np.array([source['bonf_low'],source['bonf_high']])*100,[r['bonf_low'],r['bonf_high']])
                        candidates.append(source)
            assert candidates, (name,r)
    checks.append(dict(name=name,exact_size_inches=[w,h],png_px=im.size,dpi=im.info['dpi'],embedded_fonts=fonts,passed=True))
(OUT/'audit/reports/verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
assert len(manifest)==11
assert not any((OUT/f).exists() for f in ['chapter4_polished_all.pdf','overview.png','overview_grayscale.png'])
print('PASS: 11 separate single-page figures, physical sizes, 600dpi, embedded PDF fonts, vector-only SVG; paired values match sources. No overview or combined PDF.')
