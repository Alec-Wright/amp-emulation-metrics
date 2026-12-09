# Re-analysis: old vs new parameters

All steps are scripted in `reanalysis/` (outputs in `reanalysis/out/`).

1. **Reproduction.** Medians from `listening_test/mushra_all_anonymised.csv` joined to the stored values in
   `listening_test/original_analysis/trials/*/losses_with_ancs.csv`, refit with pwlf exactly as in
   `PiecewiseFit.ipynb`, give d0 = 0.4639, m = −69.41 and the Table 2 statistics (`step1_reproduce.py`).
2. **Validation.** Recomputing every metric from the audio with the original preprocessing (`original_scheme.py`)
   reproduces all stored values to within ~1e-5 relative (MFCC bit-exactly), including the anchors
   (`step2_validate_original.py`, `step3_metrics.py`).
3. **Refit** with the preprocessing in [ampsim/README.md](../ampsim/README.md#preprocessing-specification) (`step3_metrics.py`, `step3_fit.py`).

Why the parameters differ:

- **Inconsistent loudness normalisation in the published metric values.** For the 90 emulation stimuli, the
  reference was normalised to −16 LUFS and the *same gain* was applied to the emulation (`metrics/misc.trim_and_preproc`).
  For the 60 anchors, the metrics were computed on the listening-test files, each of which had been normalised
  independently. Listeners heard every clip independently normalised. Emulations range from −7.6 to +10.4 LU relative
  to their reference (SD 2.7 LU). Under the old scheme a level mismatch that listeners never heard inflated the
  distance: |level offset| correlates −0.60 with the change in log-distance. The largest corrections are loud
  ZeroShotAmp emulations rated 97–98 whose predictions rise from about 55–62 to 69–79.
- **Bounds.** B is now the exact minimal value for each coverage. The published round values B = 10 and B = 20
  cover about 63 % and 90 % of the medians with the published model; the minima are 10.9 and 19.4.

Effect on predictions for the 150 stimuli (new model on new distances vs published model on published distances):
mean |Δ| 2.0 points, median 1.3, 90th percentile 4.6, max 17.3; 14 stimuli move by more than 5 points. The two curves
differ by less than 1 point below log10 d ≈ 1 and by at most about 3 points beyond (`reanalysis/out/step3_prediction_changes.csv`).

Other findings, which have little effect on the 150-stimulus fit:

- **BS.1770 meter rate.** `pyln.Meter` was built with the file's original rate but applied after resampling to
  44.1 kHz (`misc.py`, `test_builder.py`). Only 10 of the 150 stimuli come from 48 kHz files (error ≤ 0.13 dB).
  In the full corpus, 192 kHz references are mis-measured by up to −2.8 dB. This is fixed in `metrics/misc.py` and
  `listening_test/construction/test_builder.py`; the copy in `listening_test/original_analysis/` is left unchanged as a record.
- **Clipping in the listening-test files.** The test files were written as 16-bit WAV after normalisation. 9 of 90
  emulations, 3 references and one 2 kHz anchor exceeded full scale and were clipped (worst: RealTimeBBox fuzz, peak
  1.54, about 0.5 % of samples). Modelling this changes the fit only marginally (d0 0.458, m −71.4, r 0.900), so `ampsim` does not.
- **Deep-feature sample rates.** `frechet_audio_distance.get_embeddings` passes the sample rate only to VGGish. The
  published PANN (32 kHz), CLAP (48 kHz) and EnCodec (48 kHz) embeddings were computed from 44.1 kHz audio fed in
  without resampling. The new extraction resamples to each model's native rate.
- **Stereo.** 54 of the corpus files behind the 150 stimuli are stereo, but their channels are effectively identical
  (max difference 0.2 %); channel 0 is used.

## Fig. 7 correlations (raw metric vs median rating, 150 stimuli; JTFS and psychoacoustic loss not recomputed)

| Metric | Pearson old | Pearson new | Kendall old | Kendall new |
|---|---|---|---|---|
| MFCC ℓ1 | −0.850 | −0.861 | −0.707 | −0.727 |
| MFCC ℓ2 | −0.683 | −0.700 | −0.699 | −0.726 |
| ESR | −0.040 | −0.305 | −0.302 | −0.367 |
| MSE | −0.064 | −0.249 | −0.342 | −0.404 |
| MAE | −0.203 | −0.343 | −0.332 | −0.385 |
| SDR (bss_eval) | −0.412 | −0.432 | −0.207 | −0.214 |
| Spectral convergence | −0.183 | −0.376 | −0.374 | −0.316 |
| Log STFT | −0.772 | −0.780 | −0.667 | −0.656 |
| Linear STFT | −0.462 | −0.536 | −0.400 | −0.407 |
| MR-STFT | −0.764 | −0.811 | −0.665 | −0.683 |
| Mel-STFT | −0.760 | −0.869 | −0.688 | −0.744 |
| VGGish ℓ1 | −0.753 | −0.798 | −0.580 | −0.614 |
| PANN ℓ1 | −0.775 | −0.742 | −0.645 | −0.626 |
| CLAP ℓ1 | −0.862 | −0.864 | −0.678 | −0.678 |
| EnCodec ℓ1 | −0.734 | −0.754 | −0.580 | −0.593 |

SDR (higher is better) correlates negatively overall because the low-pass anchors keep the reference waveform below
their cutoff, which gives them a high SDR while listeners rated them near 0. On emulations alone SDR correlates +0.62.
The paper's conclusion is unchanged: time-domain metrics stay weak, and MFCC, Mel-STFT and CLAP are the strongest.

## Outputs

| Path | Contents | Preprocessing |
|---|---|---|
| `reanalysis/out/` | Re-analysis tables: the 150-stimulus table, metrics under each scheme, fits, correlations and prediction changes, plus new-scheme embeddings for the 150 stimuli (`deep_emb_indepnorm/*.npz`). | Per file |

## Reproducing

```bash
conda env create -f environment.yml && conda activate MetricEvalRelease
python -m unittest discover -s tests -t .           # or: python -m pytest tests; corpus-audio tests skip without FullCorpus/

cd reanalysis                                        # needs FullCorpus/ for steps 2-3
python step1_reproduce.py                            # published fit from stored values
python step2_validate_original.py                    # original-scheme MFCC from audio == stored
python step3_metrics.py && python step3_fit.py       # all metrics, refit, old vs new
python step4_make_fixture.py                         # regenerate tests/data fixture

python metrics/extract_embeddings.py && python metrics/extract_metrics.py   # full corpus, from the repo root
```

JTFS (needs kymatio) and the psychoacoustic loss are optional (`metrics/extras/`) and disabled in `metrics/extract_metrics.py`.
