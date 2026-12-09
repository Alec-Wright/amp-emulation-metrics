"""Write tests/data/step3_mfcc_reference.csv: the 150 stimuli, their windows, median ratings, the step-3 MFCC
distances (independent -16 LUFS normalisation) and the resulting predictions with ampsim.score.PARAMS.
Generated with librosa 0.10.2.post1 (MFCC values depend on librosa defaults; see pyproject.toml)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ampsim import score, fit

OUT = Path(__file__).resolve().parent / 'out'
pub = pd.read_csv(OUT / 'stimuli150_published.csv')
new = pd.read_csv(OUT / 'metrics150_new.csv')
assert (pub.stimulus.values == new.stimulus.values).all()
fx = pub[['trial_id', 'stimulus', 'stimulus_type', 'folder_name', 'model', 'clip_id', 'Rate_Start', 'Rate_End',
          'median']].copy()
fx['mfcc_l1'] = new.mfcc_l1.values
b = score.predict_with_bounds(fx.mfcc_l1.values)
for k, v in b.items():
    fx[k] = v
# sanity: PARAMS are the exact refit of these values
x, y = np.log10(fx.mfcc_l1.values), fx['median'].values.astype(float)
d0, m = fit.fit(x, y)
assert abs(d0 - score.PARAMS.d0) < 1e-9 and abs(m - score.PARAMS.m) < 1e-7, (d0, m)
assert fit.min_B(x, y, d0, m, .65) == score.PARAMS.B65 and fit.min_B(x, y, d0, m, .90) == score.PARAMS.B90
dst = ROOT / 'tests' / 'data' / 'step3_mfcc_reference.csv'
fx.to_csv(dst, index=False, float_format='%.12g')
print('wrote', dst, len(fx))
