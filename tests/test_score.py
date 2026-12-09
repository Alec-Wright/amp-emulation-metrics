"""Tests for ampsim.score. Run from the repo root:  python -m unittest discover -s tests -t .   (or pytest)

The reproduction test needs the corpus audio in FullCorpus/AudioExamples (not in git) and is skipped without it.
"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ampsim import fit, score

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / 'FullCorpus' / 'AudioExamples'
FIXTURE = pd.read_csv(Path(__file__).parent / 'data' / 'step3_mfcc_reference.csv')
# The fixture was generated with librosa 0.10.2.post1 / soxr 0.3.7. Other resampler versions change distances for
# non-44.1 kHz sources by up to ~5e-7 relative (e.g. librosa 0.11.0 / soxr 1.2.0); 44.1 kHz sources match to 1e-9.
REL_TOL = 1e-5      # relative, on the MFCC distance
RATING_PLACES = 3   # rating points


class TestPredict(unittest.TestCase):
    def test_saturates_at_100_and_clips_at_0(self):
        p = score.PARAMS
        self.assertEqual(score.predict(10 ** (p.d0 - 0.1)), 100.0)
        self.assertEqual(score.predict(10 ** p.d0), 100.0)
        self.assertEqual(score.predict(0.0), 100.0)
        self.assertEqual(score.predict(1e6), 0.0)
        self.assertAlmostEqual(score.predict(10 ** (p.d0 + 0.5)), 100 + p.m * 0.5)

    def test_bounds_bracket_median_and_match_eqs_11_12(self):
        p = score.PARAMS
        d = np.logspace(-0.5, 2, 200)
        b = score.predict_with_bounds(d)
        self.assertTrue(np.all(b['low90'] <= b['low65']) and np.all(b['low65'] <= b['rating']))
        self.assertTrue(np.all(b['rating'] <= b['high65']) and np.all(b['high65'] <= b['high90']))
        # lower bound saturates at dL = d0 + B/m, upper at dH = d0 - B/m
        self.assertEqual(score.predict(10 ** (p.d0 + p.B90 / p.m), B=p.B90), 100.0)
        self.assertLess(score.predict(10 ** (p.d0 + p.B90 / p.m + 1e-3), B=p.B90), 100.0)
        self.assertEqual(score.predict(10 ** (p.d0 - p.B90 / p.m), B=-p.B90), 100.0)

    def test_published_params_reproduce_table3(self):
        p = score.PUBLISHED_PARAMS
        self.assertAlmostEqual(p.d0 + p.B65 / p.m, 0.320, places=3)
        self.assertAlmostEqual(p.d0 + p.B90 / p.m, 0.176, places=3)
        self.assertAlmostEqual(p.d0 - p.B90 / p.m, 0.752, places=3)

    def test_array_and_scalar(self):
        self.assertIsInstance(score.predict(3.0), float)
        self.assertEqual(score.predict(np.array([1.0, 3.0])).shape, (2,))
        with self.assertRaises(ValueError):
            score.predict(-1.0)


class TestRefit(unittest.TestCase):
    """PARAMS are the exact least-squares refit + minimal-coverage B of the step-3 MFCC distances."""

    def test_params_reproduce(self):
        x = np.log10(FIXTURE.mfcc_l1.values)
        y = FIXTURE['median'].values.astype(float)
        d0, m = fit.fit(x, y)
        self.assertAlmostEqual(d0, score.PARAMS.d0, places=9)
        self.assertAlmostEqual(m, score.PARAMS.m, places=6)
        self.assertEqual(fit.min_B(x, y, d0, m, 0.65), score.PARAMS.B65)
        self.assertEqual(fit.min_B(x, y, d0, m, 0.90), score.PARAMS.B90)
        r, mae, rmse = fit.scores(y, score.predict(FIXTURE.mfcc_l1.values))
        self.assertAlmostEqual(r, 0.899, places=3)
        self.assertAlmostEqual(mae, 8.55, places=2)
        self.assertAlmostEqual(rmse, 11.97, places=2)

    def test_fixture_predictions(self):
        b = score.predict_with_bounds(FIXTURE.mfcc_l1.values)
        for k in ('rating', 'low65', 'high65', 'low90', 'high90'):
            np.testing.assert_allclose(b[k], FIXTURE[k].values, atol=1e-8)


@unittest.skipUnless(AUD.is_dir(), 'FullCorpus/AudioExamples not available')
class TestReproduceStep3(unittest.TestCase):
    """score_files / preprocess on the corpus audio reproduce the step-3 distances and predictions."""

    def test_emulations_default_window(self):
        emu = FIXTURE[FIXTURE.stimulus_type == 'emulation']
        for _, r in emu.iterrows():
            res = score.score_files(AUD / r.folder_name / f'{r.model}-{r.clip_id}.wav',
                                    AUD / r.folder_name / f'REF-{r.clip_id}.wav')
            with self.subTest(stimulus=r.stimulus):
                self.assertEqual(res['start'], r.Rate_Start)  # default window = listening-test window
                self.assertAlmostEqual(res['mfcc_l1'], r.mfcc_l1, delta=REL_TOL * r.mfcc_l1)
                self.assertAlmostEqual(res['rating'], r.rating, places=RATING_PLACES)
                self.assertAlmostEqual(res['low90'], r.low90, places=RATING_PLACES)
                self.assertAlmostEqual(res['high90'], r.high90, places=RATING_PLACES)

    def test_anchors_explicit_window(self):
        import scipy.signal as ss
        import soundfile as sf
        anc = FIXTURE[FIXTURE.stimulus_type != 'emulation']
        for _, r in anc.iterrows():
            ref, sr = sf.read(AUD / r.folder_name / f'REF-{r.clip_id}.wav')
            ref = score.to_mono_44k(ref, sr)[r.Rate_Start:r.Rate_End]
            cutoff = 1000 if r.model == 'anc1k' else 2000
            out = ss.sosfilt(ss.butter(4, cutoff, 'lowpass', output='sos', fs=score.SR), ref)
            res = score.score_pair(out, ref, score.SR, start=0)
            with self.subTest(stimulus=r.stimulus):
                self.assertAlmostEqual(res['mfcc_l1'], r.mfcc_l1, delta=REL_TOL * r.mfcc_l1)
                self.assertAlmostEqual(res['rating'], r.rating, places=RATING_PLACES)

    def test_gain_invariance(self):
        """Independent normalisation: scaling either clip must not change the score."""
        r = FIXTURE[FIXTURE.stimulus_type == 'emulation'].iloc[0]
        import soundfile as sf
        out, osr = sf.read(AUD / r.folder_name / f'{r.model}-{r.clip_id}.wav')
        ref, rsr = sf.read(AUD / r.folder_name / f'REF-{r.clip_id}.wav')
        a = score.score_pair(out, ref, rsr, out_sr=osr)['mfcc_l1']
        b = score.score_pair(0.1 * out, 3.0 * ref, rsr, out_sr=osr)['mfcc_l1']
        self.assertAlmostEqual(a, b, delta=1e-6 * a)


if __name__ == '__main__':
    unittest.main()
