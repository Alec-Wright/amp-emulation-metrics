import inspect
import os
from inspect import getmembers, isclass
import torch
from Utils import losses, misc
import numpy as np
from matplotlib import pyplot as plt
import soundfile as sf
from os.path import join
from glob import glob
import pandas as pd
import csv
import sounddevice as sd
import time
import shutil
from datetime import datetime
from tqdm import tqdm
import auraloss
import librosa
from main import read_metadata
import pyloudnorm as pyln
import loss_extractor
import frechet_audio_distance

if __name__ == '__main__':
    metadata_columns = {'Folder Name': str, 'Effect Class': str, 'Effect Type': str, 'Device': str,
                        'Model': str, 'Analog/Digital/SPICE': str, 'clip_id': int, 'Rating': int,
                        'Rate_Start': int, 'Rate_End': int, 'Rate_Length': float, 'num_conds': int}

    losses_to_apply = [['VGG_l1', {'func_name': 'DeepFeatLoss', 'args': {'feat': 'VGGish', 'dist': 'l1'}}],
                       ['clap_l1', {'func_name': 'DeepFeatLoss', 'args': {'feat': 'clap', 'dist': 'l1'}}],
                       ['encodec_l1', {'func_name': 'DeepFeatLoss', 'args': {'feat': 'encodec', 'dist': 'l1'}}],
                       ['pann_l1', {'func_name': 'DeepFeatLoss', 'args': {'feat': 'pann', 'dist': 'l1'}}],

                       ['mfcc_l1', {'func_name': 'mfcc', 'args': {'dist': 'l1'}}],
                       ['mfcc_l2', {'func_name': 'mfcc', 'args': {'dist': 'l2'}}],
                       ['esr_basic', {'func_name': 'ESR'}],
                       ['mse', {'func_name': 'MSE'}],
                       ['mae', {'func_name': 'MAE'}],
                       ['bss_eval', {'func_name': 'BSSEval'}],
                       ['specconv', {'func_name': 'AuraSTFT',
                                     'args': {'w_sc': 1.0, 'w_log_mag': 0.0, 'w_lin_mag': 0.0, 'w_phs': 0.0}}],
                       ['logstft', {'func_name': 'AuraSTFT',
                                    'args': {'w_sc': 0.0, 'w_log_mag': 1.0, 'w_lin_mag': 0.0, 'w_phs': 0.0}}],
                       ['linstft', {'func_name': 'AuraSTFT',
                                    'args': {'w_sc': 0.0, 'w_log_mag': 0.0, 'w_lin_mag': 1.0, 'w_phs': 0.0}}],
                       ['mrstft', {'func_name': 'AuraMRSTFT',
                                   'args': {}}],
                       # ['mrmelstft', {'func_name': 'AuraMRSTFT',
                       #            'args': {'scale': 'mel', 'sample_rate': 44100, 'n_bins': 128}}],
                       ['melstft', {'func_name': 'AuraMelSTFT',
                                    'args': {'sample_rate': 44100}}],
                       ['JTFS', {'func_name': 'JTFS', 'fs': 44100, 'dur': 3}],
                       ['psychloss', {'func_name': 'psy_acu', 'fs': 44100}]
                       ]

    embedders = {'VGG': frechet_audio_distance.FrechetAudioDistance(verbose=False),
                 'pann': frechet_audio_distance.FrechetAudioDistance(model_name='pann', sample_rate=32000),
                 'clap': frechet_audio_distance.FrechetAudioDistance(model_name='clap', sample_rate=48000,
                                                                     submodel_name='630k-audioset'),
                 'encodec': frechet_audio_distance.FrechetAudioDistance(model_name="encodec", sample_rate=48000,
                                                                        channels=2)}

    data_loc = 'webMUSHRA-master/configs/resources/audio/AudioMetricsTest'

    loud_norm = True

    loss_appl = losses.LossApplicator()
    loss_appl.add_losses(losses_to_apply)

    fs = 44100
    dur = 3

    for trial in tqdm(range(30), maxinterval=30):
        trial_dir = join(data_loc, f'trial_{trial}')
        df = pd.read_csv(join(trial_dir, 'clips.csv'))

        clips_saved = \
            [f'{stim[1].loc["Folder Name"]}-{stim[1].loc["Model"]}-{stim[1].loc["clip_id"]}' for stim in df.iterrows()]
        clips_saved += ['ref']

        aud = glob(join(trial_dir, '*.wav'))
        for i in aud:
            name = i.split('/')[-1].split('.')[0]
            if name not in clips_saved:

                with torch.inference_mode():
                    ref_clip, rfs = sf.read(join(trial_dir, 'ref.wav'))
                    ref_clip, start, end, gain = misc.trim_and_preproc(ref_clip=ref_clip, dur=3, top_db=40, fs=44100,
                                                                       rfs=rfs,
                                                                       loud_norm=loud_norm)

                    out_clip, rfs = sf.read(i)
                    out_clip = out_clip[:, 0] if out_clip.ndim == 2 else out_clip
                    if rfs != fs:
                        out_clip = librosa.resample(out_clip, orig_sr=rfs, target_sr=fs)
                    out_clip = out_clip[start:end]
                    out_clip *= gain if loud_norm else out_clip
                    if out_clip.shape[0] < dur * fs:
                        out_clip = np.concatenate((out_clip, np.zeros(dur * fs - out_clip.shape[0])))

                    assert out_clip.shape == ref_clip.shape

                    new_row = {'Folder Name': df.iloc[0, 0], 'Effect Class': df.iloc[0, 1],
                               'Effect Type': df.iloc[0, 2],
                               'Device': df.iloc[0, 3], 'Model': name.rsplit('-', maxsplit=2)[1],
                               'Analog/Digital/SPICE': df.iloc[0, 5], 'clip_id': df.iloc[0, 6], 'Rating': df.iloc[0, 7],
                               'Rate_Start': df.iloc[0, 8], 'Rate_End': df.iloc[0, 9], 'Rate_Length': df.iloc[0, 10],
                               'num_conds': df.iloc[0, 11]}

                    for loss in loss_appl.loss_funcs.keys():
                        print(f'extracting {loss}')

                        if type(loss_appl.loss_funcs[loss]).__name__ == 'DeepFeatLoss':
                            emb = embedders[loss.split('_')[0]].get_embeddings([out_clip, ref_clip], 44100)
                            emb = np.stack(emb, axis=0)
                            if loss.split('_')[0] == 'encodec':
                                emb = np.swapaxes(emb, 2, 1)
                            new_loss = loss_appl.get_loss(emb[0], emb[1], loss_name=loss).item()
                        else:
                            new_loss = loss_appl.get_loss(out_clip, ref_clip, loss_name=loss).item()

                        new_row[loss] = new_loss

                        #print(3)

                    df = pd.concat([df, pd.DataFrame(new_row, index=[0])], ignore_index=True)

                        # if np.isnan(new_loss):
                        #    print(f'nan returned by {loss}')
                        # loss_df.loc[each[0], loss] = new_loss

                # loss_df = loss_extractor.get_losses_for_clip(clip, loss_df, loss_appl)

        df.to_csv(join(trial_dir, 'losses_with_ancs.csv'), index=False)
