"""Step 1b: which of the 150 stimuli come from non-44.1 kHz sources, and how large is the
pyln.Meter(pre-resampling-rate) error on the test-folder clips built by listening_test/original_analysis/test_builder.py."""
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa, pyloudnorm as pyln, scipy.signal as ss
ROOT = Path(__file__).resolve().parents[1]; AUD = ROOT / 'FullCorpus' / 'AudioExamples'
tab = pd.read_csv(Path(__file__).parent / 'out' / 'stimuli150_published.csv'); tab['clip_id'] = tab.clip_id.astype(int)
rows = []
for (folder, clip, rs, re_), g in tab.groupby(['folder_name', 'clip_id', 'Rate_Start', 'Rate_End']):
    fs = sf.info(AUD / folder / f'REF-{clip}.wav').samplerate
    if fs == 44100:
        rows += [dict(folder=folder, clip=clip, model=m, fs=fs, err_db=0.0) for m in g.model]; continue
    def load(name):
        x, f = sf.read(AUD / folder / f'{name}-{clip}.wav')
        return librosa.resample(x, orig_sr=f, target_sr=44100, axis=0)[rs:re_]
    ref = load('REF')
    for m in g.model:
        if m.startswith('anc'):
            # anchor as in test_builder: from (normalised) ref; normalisation gain irrelevant for the error
            sos = ss.butter(4, int(m[3]) * 1000, 'lowpass', output='sos', fs=44100)
            x = ss.sosfilt(sos, ref, axis=0)
        else:
            x = load(m)
        wrong = pyln.Meter(fs).integrated_loudness(x); right = pyln.Meter(44100).integrated_loudness(x)
        # error in delivered level: applied gain = -16-wrong, true loudness after = right + (-16-wrong)
        rows.append(dict(folder=folder, clip=clip, model=m, fs=fs, err_db=right - wrong))
r = pd.DataFrame(rows)
print(r.groupby('fs').size())
aff = r[r.fs != 44100]
print(aff.groupby(['folder', 'clip', 'fs']).err_db.agg(['min', 'max']).round(2))
# level of each test stimulus relative to its trial's reference (what matters for listeners)
