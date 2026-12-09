"""Faithful re-implementation of the ORIGINAL (mixed) preprocessing used for the published metric values.

Emulation rows  : metrics/extract_metrics.get_losses_for_clip + metrics/misc.trim_and_preproc on corpus audio
                  (channel 0, resample->44.1k, trim(top_db=40), first 3 s; reference's -16 LUFS gain,
                  measured with pyln.Meter(pre-resampling rate), applied to BOTH clips).
Anchor rows     : test_builder.py (listening_test/original_analysis/) builds test-folder files (stereo, window
                  [Rate_Start:Rate_End] of the resampled corpus file, each file independently loudness-normalised with
                  pyln.Meter(pre-resampling rate), written as 16-bit WAV), then loss_extract_anchors.py
                  re-runs trim_and_preproc on test ref.wav and applies that ref gain to the anchor.
Bugs are reproduced deliberately. Do not use for new work.
"""
from pathlib import Path
import io
import numpy as np, soundfile as sf, librosa, pyloudnorm as pyln, scipy.signal as ss

FS, DUR, TOP_DB, TARG = 44100, 3, 40, -16
AUD = Path(__file__).resolve().parents[1] / 'FullCorpus' / 'AudioExamples'


def mfcc_l1(out, ref, sr=FS):
    return float(np.mean(np.abs(librosa.feature.mfcc(y=out, sr=sr) - librosa.feature.mfcc(y=ref, sr=sr))))


def trim_and_preproc(ref_clip, rfs, fs=FS, dur=DUR, top_db=TOP_DB):  # = metrics/misc.trim_and_preproc, loud_norm=True
    ref_clip = ref_clip[:, 0] if ref_clip.ndim == 2 else ref_clip
    if rfs != fs:
        ref_clip = librosa.resample(ref_clip, orig_sr=rfs, target_sr=fs)
    ref_clip, index = librosa.effects.trim(ref_clip, top_db=top_db)
    start = index[0]; end = start + dur * fs
    ref_clip = ref_clip[0:dur * fs]
    gain = 10 ** ((TARG - pyln.Meter(rfs).integrated_loudness(ref_clip)) / 20)   # Meter(rfs) bug
    ref_clip = gain * ref_clip
    if ref_clip.shape[0] < dur * fs:
        ref_clip = np.concatenate((ref_clip, np.zeros(dur * fs - ref_clip.shape[0])))
    return ref_clip, start, end, gain


def _out_with_ref_gain(out_clip, rfs, start, end, gain, fs=FS, dur=DUR):
    out_clip = out_clip[:, 0] if out_clip.ndim == 2 else out_clip
    if rfs != fs:
        out_clip = librosa.resample(out_clip, orig_sr=rfs, target_sr=fs)
    out_clip = out_clip[start:end] * gain
    if out_clip.shape[0] < dur * fs:
        out_clip = np.concatenate((out_clip, np.zeros(dur * fs - out_clip.shape[0])))
    return out_clip


def emulation_pair(folder, clip, model):
    ref, rfs = sf.read(AUD / folder / f'REF-{clip}.wav')
    ref, start, end, gain = trim_and_preproc(ref, rfs)
    out, ofs = sf.read(AUD / folder / f'{model}-{clip}.wav')
    return _out_with_ref_gain(out, ofs, start, end, gain), ref, start, end


def _pcm16(x):
    """sf.write(...wav) (default subtype PCM_16, clips |x|>1) then sf.read back, via an in-memory file."""
    buf = io.BytesIO(); sf.write(buf, x, FS, format='WAV'); buf.seek(0)
    return sf.read(buf)[0]


def _loudnorm(sig, sr):  # test_builder.loudnorm, called with the pre-resampling rate
    return 10 ** ((TARG - pyln.Meter(sr).integrated_loudness(sig)) / 20) * sig


def test_folder_files(folder, clip, rate_start, rate_end):
    """Rebuild test_builder.py's ref.wav / anc1k / anc2k for one trial (in memory)."""
    ref, fs = sf.read(AUD / folder / f'REF-{clip}.wav')
    if fs != FS:
        ref = librosa.resample(ref, orig_sr=fs, target_sr=FS, axis=0)
    ref = _loudnorm(ref[rate_start:rate_end], fs)
    if ref.ndim == 1:
        ref = np.array([ref, ref]).T
    files = {'ref': ref}
    for k in (2, 1):
        sos = ss.butter(4, k * 1000, 'lowpass', False, 'sos', 44100)
        files[f'anc{k}k'] = _loudnorm(ss.sosfilt(sos, ref, axis=0), fs)
    return {k: _pcm16(v) for k, v in files.items()}


def anchor_pair(folder, clip, anchor, rate_start, rate_end, files=None):
    files = files or test_folder_files(folder, clip, rate_start, rate_end)
    ref, start, end, gain = trim_and_preproc(files['ref'], FS)
    return _out_with_ref_gain(files[anchor], FS, start, end, gain), ref
