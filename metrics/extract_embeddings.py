"""Extract VGGish / PANN / CLAP / EnCodec embeddings for every reference and emulation clip in the corpus.

Preprocessing follows the ampsim.score contract (what listeners heard): channel 0, 44.1 kHz, 3 s window from
the reference onset (librosa.effects.trim, top_db=40), EACH clip normalised to -16 LUFS on its own. The 44.1 kHz
clip is then resampled to the model's native rate (PANN 32 kHz, CLAP/EnCodec 48 kHz; VGGish resamples
internally). The published embeddings (FullCorpus/AudioExamples/*/deep_emb/) used the reference's gain for the
emulation and fed 44.1 kHz audio unresampled to PANN/CLAP/EnCodec; they are left untouched. New embeddings go to
{output_root}/{folder}/{model}.npy with an index {model}.csv of clip paths.
Run from the repo root: python metrics/extract_embeddings.py
"""
import argparse
import os
import sys
from pathlib import Path
from os.path import join

import frechet_audio_distance
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so ampsim imports without pip install
from ampsim import score  # noqa: E402

MODELS = {
    'vggish': (dict(verbose=False), None),
    'pann': (dict(model_name='pann', sample_rate=32000), 32000),
    'clap': (dict(model_name='clap', sample_rate=48000, submodel_name='630k-audioset'), 48000),
    'encodec': (dict(model_name='encodec', sample_rate=48000, channels=2), 48000),
}

parser = argparse.ArgumentParser(description='Extract deep-feature embeddings for all clips in AudioExamples.')
parser.add_argument('--audio_dir', type=str, default='FullCorpus/AudioExamples',
                    help='Path to root audio directory containing per-model subfolders')
parser.add_argument('--output_root', type=str, default='deep_emb_indepnorm',
                    help='Root directory for the embeddings ({output_root}/{folder}/{model}.npy)')
parser.add_argument('--models', type=str, nargs='+', default=list(MODELS), choices=list(MODELS))
parser.add_argument('--dur', type=int, default=3, help='Clip duration in seconds (default: 3)')

args = parser.parse_args()


def embed(embedder, clips, model_sr):
    if model_sr is not None:
        clips = [librosa.resample(c, orig_sr=score.SR, target_sr=model_sr) for c in clips]
    emb = embedder.get_embeddings(clips, model_sr or score.SR)
    # get_embeddings swallows exceptions and returns a shorter list
    assert len(emb) == len(clips), 'frechet_audio_distance.get_embeddings failed'
    return emb


if __name__ == '__main__':
    data = pd.read_csv(join(args.audio_dir, 'clip_metadata.csv'))

    for emb_name in args.models:
        kwargs, model_sr = MODELS[emb_name]
        embedder = frechet_audio_distance.FrechetAudioDistance(**kwargs)

        for fn in tqdm(data['Folder Name'].unique()):
            rows = data.loc[data['Folder Name'] == fn]
            if rows.iloc[0]['num_conds'] <= 2:
                continue
            clip_names, clips = [], []
            for clip_num in range(1, max(rows['clip_id']) + 1):
                ref_path = f'{args.audio_dir}/{fn}/REF-{clip_num}.wav'
                ref, rfs = sf.read(ref_path)
                ref = score.to_mono_44k(ref, rfs)
                start = score.reference_onset(ref)
                clip_names.append(ref_path)
                clips.append(score.window_and_normalise(ref, start, args.dur))

                for _, row in rows.loc[rows['clip_id'] == clip_num].iterrows():
                    clip_names.append(f'{args.audio_dir}/{fn}/{row["Model"]}-{clip_num}.wav')
                    out, ofs = sf.read(clip_names[-1])
                    clips.append(score.window_and_normalise(score.to_mono_44k(out, ofs), start, args.dur))

            embeddings = embed(embedder, clips, model_sr)
            if emb_name == 'encodec':
                embeddings = np.swapaxes(np.reshape(embeddings, [len(clips), 128, -1]), 2, 1)
            else:
                embeddings = np.stack(embeddings, axis=0)

            out_dir = join(args.output_root, fn)
            os.makedirs(out_dir, exist_ok=True)
            np.save(join(out_dir, f'{emb_name}.npy'), embeddings)
            pd.DataFrame(clip_names).to_csv(join(out_dir, f'{emb_name}.csv'))
