"""Predict the median MUSHRA rating of a guitar-amplifier emulation from its MFCC distance to a reference.

Model (Wright et al., JAES 2026, refit with consistent preprocessing; see reanalysis/README.md)::

    d = log10(mfcc_l1(out, ref))
    rating(d) = 100                    if d <= d0
              = 100 + m * (d - d0)     otherwise,   clipped to [0, 100]

Bounds: shifting the saturation point to d0 + B/m (lower bound) or d0 - B/m (upper bound) gives a band that
contains 65 % (B = B65) or 90 % (B = B90) of the 150 listening-test median ratings. The bands describe the
spread in *this* dataset; they are not calibrated uncertainty intervals for new data.

Preprocessing contract (what listeners heard; the parameters are only valid for inputs prepared this way)
------------------------------------------------------------------------------------------------------
1. Mono: the first channel of each clip (arrays are (n,) or (n, channels)).
2. Resample each clip to 44.1 kHz (librosa.resample, default soxr_hq).
3. Window: the same 3 s window [start, start + 3 s) is cut from BOTH clips. By default ``start`` is the
   onset of the reference, i.e. the first sample kept by ``librosa.effects.trim(ref, top_db=40)``.
   Pass ``start`` (in 44.1 kHz samples) to override. Clips must be time-aligned.
4. Loudness: EACH windowed clip is normalised independently to -16 LUFS (ITU-R BS.1770 via pyloudnorm,
   meter at 44.1 kHz). Do NOT apply the reference's gain to the emulation.
5. If the window runs past the end of a clip it is zero-padded to 3 s (after normalisation).
6. Float processing; no 16-bit quantisation/clipping.

MFCC distance: mean absolute difference over all coefficients and frames of librosa.feature.mfcc with
defaults at 44.1 kHz (n_fft 2048, hop 512, 128 mel bands, 20 coefficients including c0), signed
coefficients (|.| applied to the difference, not to the coefficients).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 44100
TARGET_LUFS = -16.0
DURATION_S = 3.0
TOP_DB = 40.0


@dataclass(frozen=True)
class Params:
    d0: float
    m: float
    B65: float
    B90: float


#: Refit on the 150 listening-test stimuli with the preprocessing above (exact least squares; minimal B
#: reaching 65 % / 90 % coverage). In-sample r=0.899, MAE=8.55, RMSE=11.97; 10-fold CV r=0.897, MAE=8.68.
PARAMS = Params(d0=0.4536873755234269, m=-70.89025506539801, B65=9.20, B90=20.28)

#: Published values (paper Table 3). Fitted with pwlf on metric values that used the reference's gain for the
#: emulation; kept only for comparison. Do not combine with this module's preprocessing.
PUBLISHED_PARAMS = Params(d0=0.464, m=-69.4, B65=10.0, B90=20.0)


def _mono_44k(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x[:, 0]
    elif x.ndim != 1:
        raise ValueError(f'expected audio of shape (n,) or (n, channels), got {x.shape}')
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x


def reference_onset(ref: np.ndarray, top_db: float = TOP_DB) -> int:
    """Index (44.1 kHz samples) of the first sample librosa.effects.trim keeps."""
    import librosa

    return int(librosa.effects.trim(ref, top_db=top_db)[1][0])


def loudness_normalise(x: np.ndarray, target_lufs: float = TARGET_LUFS) -> np.ndarray:
    """Scale a 44.1 kHz mono clip to ``target_lufs`` integrated loudness (BS.1770)."""
    import pyloudnorm as pyln

    loud = pyln.Meter(SR).integrated_loudness(x)
    if not np.isfinite(loud):
        raise ValueError('clip is silent (loudness is -inf); cannot normalise')
    return x * 10 ** ((target_lufs - loud) / 20)


def preprocess(out: np.ndarray, ref: np.ndarray, sr: int = SR, *, out_sr: int | None = None,
               start: int | None = None, duration_s: float = DURATION_S):
    """Apply the preprocessing contract (module docstring) to an emulation/reference pair.

    Returns ``(out_w, ref_w, start)``: two 44.1 kHz mono float arrays of length ``duration_s * 44100`` and the
    window start used (44.1 kHz samples).
    """
    ref = _mono_44k(ref, sr)
    out = _mono_44k(out, sr if out_sr is None else out_sr)
    if start is None:
        start = reference_onset(ref)
    return window_and_normalise(out, start, duration_s), window_and_normalise(ref, start, duration_s), int(start)


def to_mono_44k(x: np.ndarray, sr: int) -> np.ndarray:
    """Contract steps 1-2: first channel, resampled to 44.1 kHz."""
    return _mono_44k(x, sr)


def window_and_normalise(x: np.ndarray, start: int, duration_s: float = DURATION_S) -> np.ndarray:
    """Contract steps 3-5 for ONE 44.1 kHz mono clip: cut [start, start+duration), normalise to -16 LUFS on its
    own, zero-pad to full length."""
    n = int(round(duration_s * SR))
    w = np.asarray(x, dtype=np.float64)[start:start + n]
    if len(w) == 0:
        raise ValueError('window starts beyond the end of the clip')
    w = loudness_normalise(w)
    if len(w) < n:
        w = np.concatenate((w, np.zeros(n - len(w))))
    return w


def mfcc_l1(out: np.ndarray, ref: np.ndarray) -> float:
    """Mean |MFCC(out) - MFCC(ref)| over coefficients and frames (librosa defaults, 44.1 kHz).

    Inputs must already be preprocessed (see :func:`preprocess`)."""
    import librosa

    a = librosa.feature.mfcc(y=np.asarray(out, dtype=np.float64), sr=SR)
    b = librosa.feature.mfcc(y=np.asarray(ref, dtype=np.float64), sr=SR)
    return float(np.mean(np.abs(a - b)))


def predict(distance, B: float = 0.0, params: Params = PARAMS):
    """Predicted rating for MFCC l1 distance(s) (raw, not log), clipped to [0, 100].

    ``B > 0`` gives the lower-bound model, ``B < 0`` the upper-bound model (e.g. ``B=params.B90`` and
    ``B=-params.B90`` for the 90 % band). Accepts scalars or arrays.
    """
    d = np.asarray(distance, dtype=np.float64)
    if np.any(d < 0) or np.any(np.isnan(d)):
        raise ValueError('distance must be non-negative')
    with np.errstate(divide='ignore'):
        x = np.log10(d)
    sat = params.d0 + B / params.m
    r = np.clip(np.where(x <= sat, 100.0, 100.0 + params.m * (x - sat)), 0.0, 100.0)
    return float(r) if r.ndim == 0 else r


def predict_with_bounds(distance, params: Params = PARAMS) -> dict:
    """Median prediction plus the 65 % and 90 % bands."""
    return {'rating': predict(distance, 0.0, params),
            'low65': predict(distance, params.B65, params), 'high65': predict(distance, -params.B65, params),
            'low90': predict(distance, params.B90, params), 'high90': predict(distance, -params.B90, params)}


def score_pair(out: np.ndarray, ref: np.ndarray, sr: int = SR, *, out_sr: int | None = None,
               start: int | None = None, params: Params = PARAMS) -> dict:
    """Preprocess, compute the MFCC distance and predict the rating with bounds for one pair of clips."""
    o, r, start = preprocess(out, ref, sr, out_sr=out_sr, start=start)
    d = mfcc_l1(o, r)
    return {'mfcc_l1': d, 'start': start, **predict_with_bounds(d, params)}


def score_files(out_path, ref_path, *, start: int | None = None, params: Params = PARAMS) -> dict:
    """:func:`score_pair` for two audio files (any rate/channel count soundfile can read)."""
    import soundfile as sf

    out, osr = sf.read(out_path)
    ref, rsr = sf.read(ref_path)
    return score_pair(out, ref, rsr, out_sr=osr, start=start, params=params)
