"""Fitting the saturating piecewise-linear model r(x) = 100 (x <= d0), 100 + m (x - d0) (x > d0), x = log10 d.

Exact least squares: m is closed-form for a given d0; d0 is found by a dense grid over [x_(2), x_(n-1)] and a
bounded refinement. Equivalent to the paper's pwlf set-up (2 segments, forced through 100 at the two smallest x),
but pwlf's reported SSR with forced points is not the true SSR, so pwlf's optimum (d0=0.464, m=-69.4 on the
published values) is not the least-squares solution (d0=0.498, m=-72.8 on the same data). Deterministic.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr


def _m_sse(d0, x, y):
    z = np.maximum(x - d0, 0.0)
    t = y - 100.0
    zz = z @ z
    m = (z @ t) / zz if zz > 0 else 0.0
    return m, float(np.sum((t - m * z) ** 2))


def fit(x, y, n_grid=4001):
    """Return (d0, m) minimising the squared error. ``x`` is log10 distance, ``y`` median ratings."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    xs = np.sort(x)
    grid = np.linspace(xs[1], xs[-2], n_grid)
    sse = np.array([_m_sse(g, x, y)[1] for g in grid])
    k = int(np.argmin(sse))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, n_grid - 1)]
    d0 = minimize_scalar(lambda g: _m_sse(g, x, y)[1], bounds=(a, b), method='bounded',
                         options={'xatol': 1e-10}).x
    return float(d0), float(_m_sse(d0, x, y)[0])


def predict_log(x, d0, m, B=0.0, clip=True):
    """Model on log10 distance; B > 0 lower bound, B < 0 upper bound."""
    ds = d0 + B / m
    y = np.where(np.asarray(x) <= ds, 100.0, 100.0 + m * (np.asarray(x) - ds))
    return np.clip(y, 0, 100) if clip else y


def scores(y, yhat):
    """(Pearson r, MAE, RMSE)."""
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    return pearsonr(yhat, y)[0], np.mean(np.abs(yhat - y)), np.sqrt(np.mean((yhat - y) ** 2))


def cv(x, y, seed, k=10):
    """Mean (r, MAE, RMSE) over the held-out folds of a shuffled k-fold split."""
    from sklearn.model_selection import KFold
    x = np.asarray(x, float); y = np.asarray(y, float)
    s = []
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(x):
        d0, m = fit(x[tr], y[tr])
        s.append(scores(y[te], predict_log(x[te], d0, m)))
    return np.mean(s, axis=0)


def coverage(x, y, d0, m, B):
    """Fraction of y inside [lower(B), upper(B)] (inclusive)."""
    return np.mean((y >= predict_log(x, d0, m, B)) & (y <= predict_log(x, d0, m, -B)))


def min_B(x, y, d0, m, target, step=0.01):
    """Smallest B (on a ``step`` grid) whose band covers at least ``target`` of the ratings."""
    for B in np.arange(0, 100 + step, step):
        if coverage(x, y, d0, m, B) >= target - 1e-12:
            return round(float(B), 2)
