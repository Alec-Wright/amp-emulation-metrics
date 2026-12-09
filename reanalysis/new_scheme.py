"""Consistent preprocessing: what listeners heard.
Each clip independently: channel 0 -> resample to 44.1 kHz -> window [Rate_Start:Rate_End] of the
UNTRIMMED file -> -16 LUFS (BS.1770, pyln.Meter at 44.1 kHz, i.e. the rate of the signal measured)
-> zero-pad to 3 s if short. Anchors: 4th-order Butterworth LPF (1/2 kHz) of the windowed reference,
then normalised independently. Float throughout (no 16-bit write/clip) unless pcm16=True."""
import numpy as np, soundfile as sf, librosa, pyloudnorm as pyln, scipy.signal as ss
from original_scheme import AUD, FS, DUR, TARG, _pcm16


def norm(x, fs=FS, target=TARG):
    return x * 10 ** ((target - pyln.Meter(fs).integrated_loudness(x)) / 20)


def load_window(path, start, end):
    x, f = sf.read(path)
    x = x[:, 0] if x.ndim == 2 else x
    if f != FS:
        x = librosa.resample(x, orig_sr=f, target_sr=FS)
    return x[start:end]


def _finish(x, pcm16):
    x = norm(x)
    if pcm16:
        x = _pcm16(x)
    if len(x) < DUR * FS:
        x = np.concatenate((x, np.zeros(DUR * FS - len(x))))
    return x


def pair(folder, clip, model, start, end, pcm16=False):
    ref = load_window(AUD / folder / f'REF-{clip}.wav', start, end)
    if model.startswith('anc'):
        out = ss.sosfilt(ss.butter(4, int(model[3]) * 1000, 'lowpass', output='sos', fs=FS), ref)
    else:
        out = load_window(AUD / folder / f'{model}-{clip}.wav', start, end)
    return _finish(out, pcm16), _finish(ref, pcm16)
