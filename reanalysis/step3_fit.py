"""Step 3b: validate orig-scheme metrics vs stored, refit MFCC model on new-scheme values, compare."""
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, pwlf
from scipy.stats import pearsonr, kendalltau
import fitlib as F

OUT = Path(__file__).resolve().parent / 'out'
pub = pd.read_csv(OUT / 'stimuli150_published.csv')
S = {k: pd.read_csv(OUT / f'metrics150_{k}.csv') for k in ('orig', 'new', 'new_pcm16', 'new_441feed')}
METRICS = ['mfcc_l1', 'mfcc_l2', 'esr_basic', 'mse', 'mae', 'bss_eval', 'specconv', 'logstft', 'linstft',
           'mrstft', 'melstft', 'VGG_l1', 'pann_l1', 'clap_l1', 'encodec_l1']
y = pub['median'].values.astype(float)
for k in S: assert (S[k].stimulus.values == pub.stimulus.values).all()

print('=== A. orig-scheme recompute vs stored values (max relative error) ===')
for m in METRICS:
    rel = np.abs(S['orig'][m] - pub[m]) / np.abs(pub[m])
    by = rel.groupby(pub.stimulus_type).max()
    print(f'{m:11s} emu {by["emulation"]:.1e}  anc1k {by["anchor_1k"]:.1e}  anc2k {by["anchor_2k"]:.1e}')

print('\n=== B. MFCC fits ===')
rows = []
def do_fit(label, xraw):
    x = np.log10(xraw)
    d0, m = F.fit(x, y)
    pw = pwlf.PiecewiseLinFit(x, y); xs = np.sort(x); pw.fit(2, [xs[0], xs[1]], [100, 100], seed=0)
    r, mae, rmse = F.scores(y, F.predict(x, d0, m))
    c = np.array([F.cv(x, y, s) for s in range(50)])
    b65, b90 = F.min_B(x, y, d0, m, .65), F.min_B(x, y, d0, m, .90)
    rows.append(dict(fit=label, d0=d0, m=m, pwlf_d0=pw.fit_breaks[1], pwlf_m=pw.slopes[1], r=r, MAE=mae, RMSE=rmse,
                     cv_r=c[:, 0].mean(), cv_MAE=c[:, 1].mean(), cv_RMSE=c[:, 2].mean(),
                     cv_seed0=tuple(np.round(c[0], 3)), B65=b65, B90=b90,
                     cov_B10=F.coverage(x, y, d0, m, 10), cov_B20=F.coverage(x, y, d0, m, 20),
                     maxerr=np.max(np.abs(F.predict(x, d0, m) - y))))
    return d0, m
p_old_ls = do_fit('published values (stored)', pub.mfcc_l1.values)
p_old = (0.464, -69.4)  # published Table 3 model
p_new = do_fit('new: indep. -16 LUFS', S['new'].mfcc_l1.values)
p_pcm = do_fit('new + 16-bit clip', S['new_pcm16'].mfcc_l1.values)
p_emu = None
fits = pd.DataFrame(rows); fits.to_csv(OUT / 'step3_fits.csv', index=False)
pd.set_option('display.width', 250)
print(fits.drop(columns=['cv_seed0']).round(4).T.to_string())
for lbl, (d0, m) in [('old', p_old), ('new', p_new)]:
    for B in (fits.loc[0 if lbl == 'old' else 1, 'B65'], fits.loc[0 if lbl == 'old' else 1, 'B90']):
        print(f'{lbl}: B={B}: dL={d0 + B / m:.3f} dH={d0 - B / m:.3f}')

print('\n=== C. MFCC value changes old -> new ===')
x_old, x_new = np.log10(pub.mfcc_l1.values), np.log10(S['new'].mfcc_l1.values)
dlog = x_new - x_old
print(pd.DataFrame({'type': pub.stimulus_type, 'dlog10': dlog}).groupby('type').dlog10.describe().round(4).to_string())

print('\n=== D. Prediction changes per stimulus ===')
pred_old = F.predict(x_old, *p_old)                 # published model, published values
pred_new = F.predict(x_new, *p_new)                 # refit model, new values
pred_mix = F.predict(x_new, *p_old)                 # published params applied to new preprocessing
pc = pub[['trial_id', 'stimulus', 'stimulus_type', 'median']].assign(mfcc_old=pub.mfcc_l1, mfcc_new=S['new'].mfcc_l1,
        pred_old=pred_old, pred_new=pred_new, pred_oldparams_newpre=pred_mix, delta=pred_new - pred_old)
pc.to_csv(OUT / 'step3_prediction_changes.csv', index=False)
for name, d in [('refit vs published', pred_new - pred_old), ('published params on new preprocessing vs published', pred_mix - pred_old)]:
    a = np.abs(d)
    print(f'{name}: mean|Δ|={a.mean():.2f} median={np.median(a):.2f} p90={np.percentile(a,90):.2f} max={a.max():.2f}; '
          f'#|Δ|>5: {(a>5).sum()}, >10: {(a>10).sum()}')
print('largest |Δ| (refit vs published):')
print(pc.reindex(pc.delta.abs().sort_values(ascending=False).index).head(10).round(2).to_string(index=False))
grid = np.linspace(-0.3, 1.6, 9)
print('model curves old vs new at log10 d =', np.round(grid, 2)); print(' old', np.round(F.predict(grid, *p_old), 1)); print(' new', np.round(F.predict(grid, *p_new), 1))

print('\n=== E. Fig. 7 correlations (raw metric vs median): stored | new | Δ ===')
cr = []
for m in METRICS:
    a, b = pub[m].values, S['new'][m].values
    cr.append(dict(metric=m, pearson_old=pearsonr(a, y)[0], pearson_new=pearsonr(b, y)[0],
                   kendall_old=kendalltau(a, y)[0], kendall_new=kendalltau(b, y)[0],
                   pearson_new_441feed=pearsonr(S['new_441feed'][m], y)[0] if m in S['new_441feed'] else np.nan,
                   kendall_new_441feed=kendalltau(S['new_441feed'][m], y)[0] if m in S['new_441feed'] else np.nan,
                   pearson_old_emu_only=pearsonr(a[pub.stimulus_type == 'emulation'], y[pub.stimulus_type == 'emulation'])[0]))
cr = pd.DataFrame(cr); cr.to_csv(OUT / 'step3_correlations.csv', index=False)
print(cr.round(3).to_string(index=False))
