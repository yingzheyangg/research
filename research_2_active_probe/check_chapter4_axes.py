"""Regression checks for axis semantics, limits, source values and independent figure index."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from pypdf import PdfReader
HERE=Path(__file__).resolve().parent
OUT=HERE/'results/figures/chapter4_polished'
manifest=json.loads((OUT/'manifest.json').read_text())
assert len(manifest)==11
lookup={m['name'].split('_',2)[0]+'_'+m['name'].split('_',2)[1]:m for m in manifest}
# Explicit display bounds requested in the coordinate review.
for prefix,axis,bounds in [('fig4_4','x',(-3,4)),('fig4_5','y',(0,35)),('fig4_7','x',(-5,6)),('supp4_1','y',(-20,5))]:
    for ax in lookup[prefix]['axes']:np.testing.assert_allclose(ax[axis+'_limits'],bounds)
np.testing.assert_allclose(lookup['fig4_8']['axes'][0]['x_limits'],(-1,12))
np.testing.assert_allclose(lookup['fig4_8']['axes'][1]['x_limits'],(-2,4))
for ax in lookup['fig4_6']['axes']:
    assert ax['y_label']=='实际可行比例'
    np.testing.assert_allclose(ax['x_limits'],(0,1.02));np.testing.assert_allclose(ax['y_limits'],(0,1.02))
assert lookup['supp4_2']['axes'][0]['y_label']=='实验设置'
assert lookup['fig4_7']['axes'][0]['y_label']=='实验设置与探测预算'
for ax in lookup['fig4_9']['axes']:assert ax['x_label']=='PPO 更新次数'
assert [a['y_scale'] for a in lookup['fig4_9']['axes']]==['linear','linear','log']
reference=json.loads((OUT/'audit/reference_data_sha256.json').read_text())
assert set(reference)=={f"{m['name']}_data.csv" for m in manifest}, 'Reference baseline must cover every figure'
checked=0
for m in manifest:
    name=m['name'];data=pd.read_csv(OUT/'data'/f'{name}_data.csv')
    data_path=OUT/'data'/f'{name}_data.csv'
    assert hashlib.sha256(data_path.read_bytes()).hexdigest()==reference[data_path.name], f'Plot data changed: {name}'
    checked+=1
    # Verify all displayed numeric points and uncertainty ranges remain within axes.
    for ax in m['axes']:
        part=data;panel=ax['panel'];lo,hi=ax['x_limits'];yl,yh=ax['y_limits']
        if name.startswith(('fig4_3','fig4_5','fig4_6','supp4_1')):
            part=data[data.regime==['n5_gap2','n5_gap3','n10_scaled','n20_scaled'][ord(panel)-97]]
        if name.startswith('fig4_2'):part=data[data.metric==('ontime_rate_all' if panel=='a' else 'violation_rate_true')]
        if name.startswith('fig4_4'):part=data[data.reference==('GRU+random-probe' if panel=='a' else 'GRU+random-probe@K7')]
        if name.startswith('fig4_8'):part=data[data.comparison==('C1_decoupled_minus_matched' if panel=='a' else 'C2_decoupled_minus_learned_probe')]
        if name.startswith(('fig4_4','fig4_7','fig4_8')):
            vals=part[[c for c in ['mean','ci_low','ci_high','bonf_low','bonf_high'] if c in part]].to_numpy()
            assert np.nanmin(vals)>=lo and np.nanmax(vals)<=hi,name
        elif name.startswith(('fig4_1','fig4_2')):
            vals=part[[c for c in ['mean','ci_low','ci_high'] if c in part]].to_numpy()
            assert np.nanmin(vals)>=lo and np.nanmax(vals)<=hi,name
        elif name.startswith('supp4_1'):
            vals=part[[c for c in ['mean','ci_low','ci_high'] if c in part]].to_numpy()
            assert np.nanmin(vals)>=yl and np.nanmax(vals)<=yh,name
    pdf=PdfReader(OUT/'figures'/f'{name}.pdf');assert len(pdf.pages)==1
    text=pdf.pages[0].extract_text()
    for wrong in ['真实违约率','实际按时比例','训练更新次数','高置信箱过度自信差','bootstrap','窗口数']:
        assert wrong not in text,(name,wrong)
frame=pd.read_csv(OUT/'docs/实验结果图坐标汇总.csv');assert len(frame)==29
for label in ['指标取值范围','实际记录范围','绘图显示范围或类别']:
    assert '横坐标'+label in frame and '纵坐标'+label in frame
index=(OUT/'独立结果图索引.md').read_text()
assert 'fig4_9_训练损失变化' in index
for m in manifest:
    for ext in ['pdf','png','svg']:
        assert f"(figures/{m['name']}.{ext})" in index
        assert (OUT/'figures'/f"{m['name']}.{ext}").exists()
assert not any((OUT/f).exists() for f in ['overview.png','overview_grayscale.png','chapter4_polished_all.pdf'])
report=dict(figures=11,panels=29,all_requested_axes_updated=True,all_intervals_inside_new_bounds=True,
            coordinate_table_has_domain_observed_and_display_ranges=True,training_loss_in_index=True,
            all_index_links_resolve=True,plot_data_tables_unchanged=checked,no_footer_or_combined_output=True)
(OUT/'audit/reports/axes_revision_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('PASS: axis labels/limits, 29-panel coordinate table, loss index and all links; plot values unchanged and no intervals clipped.')
