"""Verify the independent loss-curve figure against all 12 original CSV logs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parent/'results'
OUT=ROOT/'figures/chapter4_polished'
data=pd.read_csv(OUT/'data/fig4_9_训练损失变化_data.csv')
folders={'n5_gap2':'stage2_n5g2_nofree','n5_gap3':'stage2_n5g3_nofree',
         'n10_scaled':'stage2_n10s','n20_scaled':'stage2_n20s'}
assert len(data)==4*3*489*3
assert set(data.model_seed)=={101,198,295}
for regime,folder in folders.items():
    for seed in (101,198,295):
        source=pd.read_csv(ROOT/folder/'vis0.2'/f'gru_annealB_seed{seed}'/'research_2_stage2_training.csv')
        for metric in ('loss','actor_loss','cost_value_loss'):
            d=data[(data.regime==regime)&(data.model_seed==seed)&(data.metric==metric)].sort_values('update')
            np.testing.assert_array_equal(d['update'],source['update'])
            np.testing.assert_allclose(d.raw_value,source[metric],rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(d.rolling_mean_20,source[metric].rolling(20,min_periods=1).mean(),rtol=1e-12,atol=1e-14)
manifest=json.loads((OUT/'manifest.json').read_text())
m=next(m for m in manifest if m['name']=='fig4_9_训练损失变化')
assert [a['y_scale'] for a in m['axes']]==['linear','linear','log']
pdf=PdfReader(OUT/'figures/fig4_9_训练损失变化.pdf');assert len(pdf.pages)==1
text=pdf.pages[0].extract_text()
assert 'bootstrap' not in text and '窗口数' not in text
report=dict(figure=m['name'],original_log_files=12,model_seeds=[101,198,295],updates_per_seed=489,
            plotted_seed_metric_records=len(data),source_values_verified=True,rolling_window=20,
            rolling_direction='trailing',rolling_min_periods=1,band='min/max over three smoothed seeds, not CI',
            y_scales=['linear','linear','log'],single_page_pdf=True,no_footer=True)
(OUT/'audit/reports/training_loss_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('PASS: 17,604 raw values and rolling averages match 12 logs; seed scope, axis scales and single-page output verified.')
