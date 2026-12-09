"""Step 1: reproduce the published MFCC piecewise-linear fit from the anonymised ratings
and the stored per-trial metric values (listening_test/original_analysis/trials/*/losses_with_ancs.csv)."""
from pathlib import Path
import numpy as np, pandas as pd, pwlf
from scipy.stats import pearsonr, kendalltau
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
LT = ROOT / 'listening_test'
OUT = Path(__file__).resolve().parent / 'out'; OUT.mkdir(exist_ok=True)


def build_table():
    d = pd.read_csv(LT / 'mushra_all_anonymised.csv')
    d = d[(~d.excluded) & (d.stimulus_type != 'reference')]
    assert d.participant_id.nunique() == 23
    g = d.groupby(['trial_id', 'stimulus'])
    tab = g.agg(stimulus_type=('stimulus_type', 'first'), folder_name=('folder_name', 'first'),
                model=('model', 'first'), clip_id=('clip_id', lambda s: int(s.iloc[0])),
                n=('rating_score', 'size'),
                median=('rating_score', lambda x: np.percentile(x, 50)),
                mean=('rating_score', 'mean')).reset_index()
    assert len(tab) == 150 and (tab.n == 23).all()
    losses = []
    for t in range(30):
        ls = pd.read_csv(LT / 'original_analysis' / 'trials' / f'trial_{t}' / 'losses_with_ancs.csv')
        ls['trial_id'] = f'trial_{t}'
        ls['stimulus'] = 'C' + ls['Folder Name'] + '-' + ls['Model'] + '-' + ls['clip_id'].astype(str)
        losses.append(ls)
    losses = pd.concat(losses)
    metric_cols = list(losses.columns[12:-2])
    tab = tab.merge(losses[['trial_id', 'stimulus', 'Rate_Start', 'Rate_End'] + metric_cols],
                    on=['trial_id', 'stimulus'], how='left', validate='1:1')
    assert tab[metric_cols].drop(columns=['JTFS', 'psychloss'], errors='ignore').notna().all().all()
    return tab, metric_cols


def fit_pw(x, y):
    """Exactly as util.fit_piecewise / PiecewiseFit.ipynb: 2 segments, forced through 100 at the two smallest x."""
    xs = np.sort(x)
    m = pwlf.PiecewiseLinFit(x, y)
    m.fit(2, [xs[0], xs[1]], [100, 100])
    return m


def params(model):
    d0 = model.fit_breaks[1]
    slope = model.slopes[1]
    return d0, slope, model.slopes[0], model.fit_breaks


def predict(x, d0, m, B=0.0):
    """Eq. 10-12: 100 for x<=d0-B/m... bound shift via B (B>0 -> lower bound)."""
    dsat = d0 + B / m
    return np.clip(np.where(x <= dsat, 100.0, 100 + m * (x - dsat)), 0, 100)


def scores(y, yhat):
    return pearsonr(yhat, y)[0], np.mean(np.abs(yhat - y)), np.sqrt(np.mean((yhat - y) ** 2))


def cv(x, y, seed, k=10):
    rs, maes, rmses = [], [], []
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(x):
        mdl = fit_pw(x[tr], y[tr])
        yh = mdl.predict(x[te])
        r, mae, rmse = scores(y[te], yh)
        rs.append(r); maes.append(mae); rmses.append(rmse)
    return np.mean(rs), np.mean(maes), np.mean(rmses)


def coverage(x, y, d0, m, B):
    lo, hi = predict(x, d0, m, B), predict(x, d0, m, -B)
    return np.mean((y >= lo) & (y <= hi))


def min_B(x, y, d0, m, target):
    for B in np.arange(0, 60.01, 0.01):
        if coverage(x, y, d0, m, B) >= target:
            return B


def report(tab, col, label):
    x = np.log10(tab[col].values); y = tab['median'].values.astype(float)
    mdl = fit_pw(x, y)
    d0, m, s0, br = params(mdl)
    yh = mdl.predict(x)
    r, mae, rmse = scores(y, yh)
    cvs = np.array([cv(x, y, s) for s in range(50)])
    print(f'\n== {label} ({col}) ==')
    print(f'breaks={br}, slope seg1={s0:.3g} (should be ~0), d0={d0:.4f}, m={m:.2f}')
    print(f'in-sample  r={r:.3f} MAE={mae:.2f} RMSE={rmse:.2f}  max|err|={np.max(np.abs(yh-y)):.1f}')
    print(f'10-fold CV seed0: r={cvs[0,0]:.3f} MAE={cvs[0,1]:.2f} RMSE={cvs[0,2]:.2f}')
    print(f'10-fold CV mean over 50 seeds: r={cvs[:,0].mean():.3f}±{cvs[:,0].std():.3f} '
          f'MAE={cvs[:,1].mean():.2f}±{cvs[:,1].std():.2f} RMSE={cvs[:,2].mean():.2f}±{cvs[:,2].std():.2f}')
    # pwlf prediction vs clipped closed-form (pwlf line extrapolates <0 and isn't clipped)
    print(f'pwlf predictions <0: {(yh<0).sum()}, min={yh.min():.1f}')
    for B in (10, 20):
        print(f'B={B}: dL={d0+B/m:.3f} dH={d0-B/m:.3f} coverage={coverage(x,y,d0,m,B):.3f}')
    for t in (0.65, 0.90):
        print(f'smallest B for {t:.0%} coverage: {min_B(x,y,d0,m,t):.2f}')
    return mdl


if __name__ == '__main__':
    tab, metric_cols = build_table()
    tab.to_csv(OUT / 'stimuli150_published.csv', index=False)
    print(tab.stimulus_type.value_counts().to_dict())
    print('medians identical to original np.percentile? n stimuli at 100:', (tab['median'] == 100).sum())
    report(tab, 'mfcc_l1', 'Published MFCC (all 150 incl. anchors)')
    report(tab, 'clap_l1', 'Published CLAP (all 150 incl. anchors)')
    # Fig. 7 correlations with stored values
    rows = []
    for c in metric_cols:
        v = tab[c].values.astype(float); ok = np.isfinite(v)
        rows.append((c, pearsonr(v[ok], tab['median'][ok])[0], kendalltau(v[ok], tab['median'][ok])[0], ok.sum()))
    corr = pd.DataFrame(rows, columns=['metric', 'pearson', 'kendall', 'n'])
    corr.to_csv(OUT / 'corr_published.csv', index=False)
    print('\nFig. 7 (stored values, raw metric vs median):'); print(corr.round(3).to_string(index=False))
