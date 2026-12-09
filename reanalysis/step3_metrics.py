"""Step 3a: compute all metrics (except JTFS, psychloss) for the 150 listening-test stimuli under
  orig        original mixed scheme (validation against stored values)
  new         independent -16 LUFS normalisation of both clips (float)
  new_pcm16   as new, plus the 16-bit write/clip of the test files (exactly what was played)
Deep features: for 'new' the audio is resampled from 44.1 kHz to each model's native rate (PANN 32 kHz,
CLAP/EnCodec 48 kHz; VGGish resamples internally). 'new_441feed' keeps the original (incorrect) behaviour of
feeding 44.1 kHz audio unresampled to PANN/CLAP/EnCodec, for comparison; 'orig' also uses the original feed.
Embeddings for 'new' are saved to reanalysis/out/deep_emb_indepnorm/ (published deep_emb untouched)."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch, librosa
warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'metrics'))
import losses  # metrics/losses.py
import original_scheme as O, new_scheme as N
import frechet_audio_distance as fad_

OUT = HERE / 'out'
SIGNAL_METRICS = [
    ['mfcc_l1', {'func_name': 'mfcc', 'args': {'dist': 'l1'}}],
    ['mfcc_l2', {'func_name': 'mfcc', 'args': {'dist': 'l2'}}],
    ['esr_basic', {'func_name': 'ESR'}], ['mse', {'func_name': 'MSE'}], ['mae', {'func_name': 'MAE'}],
    ['bss_eval', {'func_name': 'BSSEval'}],
    ['specconv', {'func_name': 'AuraSTFT', 'args': {'w_sc': 1.0, 'w_log_mag': 0.0, 'w_lin_mag': 0.0, 'w_phs': 0.0}}],
    ['logstft', {'func_name': 'AuraSTFT', 'args': {'w_sc': 0.0, 'w_log_mag': 1.0, 'w_lin_mag': 0.0, 'w_phs': 0.0}}],
    ['linstft', {'func_name': 'AuraSTFT', 'args': {'w_sc': 0.0, 'w_log_mag': 0.0, 'w_lin_mag': 1.0, 'w_phs': 0.0}}],
    ['mrstft', {'func_name': 'AuraMRSTFT', 'args': {}}],
    ['melstft', {'func_name': 'AuraMelSTFT', 'args': {'sample_rate': 44100}}],
]
DEEP = {'VGG_l1': ('vggish', dict(verbose=False), None), 'pann_l1': ('pann', dict(model_name='pann', sample_rate=32000), 32000),
        'clap_l1': ('clap', dict(model_name='clap', sample_rate=48000, submodel_name='630k-audioset'), 48000),
        'encodec_l1': ('encodec', dict(model_name='encodec', sample_rate=48000, channels=2), 48000)}


def build_pairs(tab):
    pairs = {'orig': [], 'new': [], 'new_pcm16': []}
    for (folder, clip, rs, re_), g in tab.groupby(['folder_name', 'clip_id', 'Rate_Start', 'Rate_End'], sort=False):
        files = None
        for idx, r in g.iterrows():
            if r.stimulus_type == 'emulation':
                o, ref, *_ = O.emulation_pair(folder, clip, r.model)
            else:
                files = files or O.test_folder_files(folder, clip, rs, re_)
                o, ref = O.anchor_pair(folder, clip, r.model, rs, re_, files)
            pairs['orig'].append((idx, o, ref))
            pairs['new'].append((idx, *N.pair(folder, clip, r.model, rs, re_)))
            pairs['new_pcm16'].append((idx, *N.pair(folder, clip, r.model, rs, re_, pcm16=True)))
    return pairs


def embed(embedder, clips, sr_model):
    if sr_model:
        clips = [librosa.resample(c, orig_sr=44100, target_sr=sr_model) for c in clips]
    e = embedder.get_embeddings(clips, sr_model or 44100)
    assert len(e) == len(clips), 'get_embeddings swallowed an exception'
    return e


if __name__ == '__main__':
    tab = pd.read_csv(OUT / 'stimuli150_published.csv')
    pairs = build_pairs(tab)
    print('pairs built; any zero-padding needed:', any(np.all(o[-100:] == 0) for _, o, _ in pairs['new']))
    la = losses.LossApplicator(); la.add_losses([[n, {k: (dict(v) if isinstance(v, dict) else v) for k, v in a.items()}] for n, a in SIGNAL_METRICS])
    results = {}
    with torch.inference_mode():
        for scheme, plist in pairs.items():
            df = tab[['trial_id', 'stimulus', 'stimulus_type', 'median']].copy()
            for name in la.loss_funcs:
                df.loc[[i for i, _, _ in plist], name] = [float(np.squeeze(la.get_loss(o, r, loss_name=name))) for _, o, r in plist]
            results[scheme] = df
            print('signal metrics done:', scheme, flush=True)
        results['new_441feed'] = tab[['trial_id', 'stimulus', 'stimulus_type', 'median']].copy()
        emb_dir = OUT / 'deep_emb_indepnorm'; emb_dir.mkdir(exist_ok=True)
        for col, (feat, kw, sr_model) in DEEP.items():
            embedder = fad_.FrechetAudioDistance(**kw)
            for key, scheme, rs in (('orig', 'orig', None), ('new_441feed', 'new', None), ('new', 'new', sr_model),
                                    ('new_pcm16', 'new_pcm16', sr_model)):
                plist = pairs[scheme]
                eo = embed(embedder, [o for _, o, _ in plist], rs); er = embed(embedder, [r for _, _, r in plist], rs)
                results[key].loc[[i for i, _, _ in plist], col] = [float(np.mean(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in zip(eo, er)]
                if key == 'new':
                    np.savez_compressed(emb_dir / f'{feat}.npz', stimulus=np.array([f'{tab.trial_id[i]}/{tab.stimulus[i]}' for i, _, _ in plist]),
                                        out=np.stack([np.asarray(a) for a in eo]), ref=np.stack([np.asarray(b) for b in er]))
            print('deep done:', col, flush=True)
    for k, df in results.items():
        df.to_csv(OUT / f'metrics150_{k}.csv', index=False)
