"""Perceptual similarity scoring for guitar-amplifier emulations (MFCC distance -> predicted MUSHRA rating).

    from ampsim import score
    result = score.score_files('emulation.wav', 'reference.wav')   # {'mfcc_l1', 'rating', 'low90', ...}

``ampsim.fit`` (refitting; needs the "fit" extra: scipy, scikit-learn) is imported on first use.
"""
from . import score
from .score import (PARAMS, PUBLISHED_PARAMS, Params, mfcc_l1, predict, predict_with_bounds, preprocess,
                    score_files, score_pair)

__all__ = ['fit', 'score', 'PARAMS', 'PUBLISHED_PARAMS', 'Params', 'mfcc_l1', 'predict', 'predict_with_bounds',
           'preprocess', 'score_files', 'score_pair']


def __getattr__(name):
    if name == 'fit':
        import importlib
        return importlib.import_module('.fit', __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
