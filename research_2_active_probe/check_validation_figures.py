"""Verify the three independent validation figures against source logs/results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results'
OUT=ROOT/'figures/chapter4_validation'
REGIMES=('n5_gap2','n5_gap3','n10_scaled','n20_scaled')
FOLDERS={'n5_gap2':'stage2_n5g2_nofree','n5_gap3':'stage2_n5g3_nofree','n10_scaled':'stage2_n10s','n20_scaled':'stage2_n20s'}
SEEDS=(101,198,295)
names=['fig4_10_训练稳定性','fig4_11_训练效率','fig4_12_场景性能总览','fig4_13_四方法场景对比']

def training(g,s):
    return pd.read_csv(ROOT/FOLDERS[g]/'vis0.2'/f'gru_annealB_seed{s}'/'research_2_stage2_training.csv')

assert set(names)=={m['name'] for m in json.loads((OUT/'manifest.json').read_text())}
for name in names:
    for ext in ('pdf','png','svg'):
        assert (OUT/'figures'/f'{name}.{ext}').exists()
    pdf=PdfReader(OUT/'figures'/f'{name}.pdf');assert len(pdf.pages)==1
    im=Image.open(OUT/'figures'/f'{name}.png');assert im.info['dpi'][0]>=599
    assert '<image' not in (OUT/'figures'/f'{name}.svg').read_text()

d=pd.read_csv(OUT/'data/fig4_10_训练稳定性_data.csv')
assert len(d)==4*3*49*3
for g in REGIMES:
    for seed in SEEDS:
        src=training(g,seed);src=src[src.val_J0.notna()].sort_values('update')
        for metric in ('val_J0','val_CVaR','val_reject_rate'):
            a=d[(d.regime==g)&(d.model_seed==seed)&(d.metric==metric)].sort_values('update')
            np.testing.assert_array_equal(a['update'].to_numpy(),src['update'].to_numpy())
            scale=100 if metric=='val_reject_rate' else 1
            np.testing.assert_allclose(a.value,src[metric]*scale,rtol=1e-12,atol=1e-12)

d=pd.read_csv(OUT/'data/fig4_11_训练效率_data.csv');assert len(d)==3*3*3
for g in ('n5_gap2','n10_scaled','n20_scaled'):
    for seed in SEEDS:
        src=training(g,seed)
        for metric,scale in [('update_seconds',1.0),('env_steps_per_second',1.0),('elapsed_seconds',1/3600)]:
            a=d[(d.regime==g)&(d.model_seed==seed)&(d.metric==metric)].value.iloc[0]
            expected=(src[metric].median() if metric!='elapsed_seconds' else src[metric].iloc[-1])*scale
            assert abs(a-expected)<1e-12

d=pd.read_csv(OUT/'data/fig4_12_场景性能总览_data.csv');assert len(d)==4*3*3
for g in REGIMES:
    src=pd.read_csv(ROOT/'final_test_decoupled'/g/'research_2_decoupled_episodes.csv')
    for arm in ['H-fastest+random-probe','GRU-learned-probe','GRU+stale-probe']:
        for metric in ['ontime_rate_all','violation_rate_true','reject_rate']:
            a=d[(d.regime==g)&(d.arm==arm)&(d.metric==metric)].iloc[0]
            per_window=src[src.arm==arm].groupby('window')[metric].mean().to_numpy()
            idx=np.random.default_rng(20261023).integers(len(per_window),size=(2000,len(per_window)))
            lo,hi=np.quantile(per_window[idx].mean(axis=1),[.025,.975])
            np.testing.assert_allclose([a['mean'],a['ci_low'],a['ci_high']],np.array([per_window.mean(),lo,hi])*100,rtol=0,atol=1e-12)

d=pd.read_csv(OUT/'data/fig4_13_四方法场景对比_data.csv');assert len(d)==4*4*3
for g in REGIMES:
    src=pd.read_csv(ROOT/'final_test_decoupled'/g/'research_2_decoupled_episodes.csv')
    for arm in ['H-fastest','H-fastest+random-probe','GRU+random-probe','GRU+stale-probe']:
        for metric in ['ontime_rate_all','violation_rate_true','reject_rate']:
            a=d[(d.regime==g)&(d.arm==arm)&(d.metric==metric)].iloc[0]
            per_window=src[src.arm==arm].groupby('window')[metric].mean().to_numpy()
            idx=np.random.default_rng(20261023).integers(len(per_window),size=(2000,len(per_window)))
            lo,hi=np.quantile(per_window[idx].mean(axis=1),[.025,.975])
            np.testing.assert_allclose([a['mean'],a['ci_low'],a['ci_high']],np.array([per_window.mean(),lo,hi])*100,rtol=0,atol=1e-12)

assert not (OUT/'chapter4_validation_all.pdf').exists()
(OUT/'audit/reports/verification.json').write_text(json.dumps(dict(figures=4,source_logs=12,registered_seeds=list(SEEDS),
    stability_records=len(pd.read_csv(OUT/'data/fig4_10_训练稳定性_data.csv')),
    efficiency_records=len(pd.read_csv(OUT/'data/fig4_11_训练效率_data.csv')),
    performance_records=len(pd.read_csv(OUT/'data/fig4_12_场景性能总览_data.csv')),
    four_method_records=len(pd.read_csv(OUT/'data/fig4_13_四方法场景对比_data.csv')),
    all_source_values_verified=True,separate_single_page_outputs=True),ensure_ascii=False,indent=2))
print('PASS: four validation figures, source logs/results and 12 independent files verified.')
