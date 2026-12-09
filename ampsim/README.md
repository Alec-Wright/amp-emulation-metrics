# ampsim

Scorer: MFCC ℓ1 distance between an emulation and its reference → predicted median MUSHRA rating. Usage and installation: [main README](../README.md).

## The model

With `d = log10(MFCC ℓ1 distance)`:

```
rating(d) = 100                 if d <= d0
          = 100 + m (d - d0)    otherwise,          clipped to [0, 100]
```

Lower/upper bounds use the same slope and saturate at `dL = d0 + B/m` and `dH = d0 - B/m`; B is the smallest value
for which the band contains 65 % or 90 % of the 150 listening-test median ratings. The bands describe the spread in
this dataset and are not calibrated uncertainty intervals for new data.

| Parameters | d0 | m | B (65 %) | dL / dH (65 %) | B (90 %) | dL / dH (90 %) |
|---|---|---|---|---|---|---|
| **`ampsim.score.PARAMS` (use these)** | 0.4537 | −70.89 | 9.20 | 0.324 / 0.583 | 20.28 | 0.168 / 0.740 |
| Published (paper Table 3) — `PUBLISHED_PARAMS` | 0.464 | −69.4 | 10 | 0.320 / 0.610* | 20 | 0.176 / 0.752 |

Fit quality on the 150 stimuli (median rating as target):

| | r | MAE | RMSE | 10-fold CV r / MAE / RMSE (mean of 50 random splits) |
|---|---|---|---|---|
| New | 0.899 | 8.55 | 11.97 | 0.897 / 8.68 / 11.88 |
| Published | 0.885 | 9.04 | 12.76 | 0.882 / 9.17 / 12.57 (paper: 0.88 / 9.3 / 12.5, one split) |

The largest single-stimulus error is 47 points (published fit: 50).

## Preprocessing specification

`PARAMS` are only valid for distances computed this way (implemented in `ampsim.score.preprocess`):

1. Mono: the first channel of each clip.
2. Resample each clip to 44.1 kHz (`librosa.resample`, default `soxr_hq`).
3. Window: cut the same 3 s window `[start, start + 3 s)` from both clips. By default `start` is the reference onset,
   the first sample kept by `librosa.effects.trim(ref, top_db=40)`. This is the window used in the listening test
   (`Rate_Start`/`Rate_End`). The clips must be time-aligned.
4. Loudness: normalise **each** windowed clip independently to −16 LUFS (ITU-R BS.1770, `pyloudnorm.Meter(44100)`).
   Do not apply the reference's gain to the emulation.
5. Zero-pad to 3 s if the window runs past the end of a clip (after normalisation).
6. Float processing, no 16-bit quantisation.

MFCC ℓ1 distance: `mean(|MFCC(out) − MFCC(ref)|)` over all coefficients and frames, using `librosa.feature.mfcc` with
defaults at 44.1 kHz (n_fft 2048, hop 512, 128 mel bands, 20 coefficients including c0) and signed coefficients.
