"""Step 2: recompute mfcc_l1 for the 150 stimuli from audio with the ORIGINAL mixed scheme and
compare with the stored values in losses_with_ancs.csv."""
from pathlib import Path
import numpy as np, pandas as pd
import original_scheme as os_

OUT = Path(__file__).resolve().parent / 'out'
tab = pd.read_csv(OUT / 'stimuli150_published.csv')
res = []
for (folder, clip, rs, re_), g in tab.groupby(['folder_name', 'clip_id', 'Rate_Start', 'Rate_End']):
    files = None
    for _, r in g.iterrows():
        if r.stimulus_type == 'emulation':
            out, ref, start, end = os_.emulation_pair(folder, clip, r.model)
            win_ok = (start, end) == (rs, re_)
        else:
            files = files or os_.test_folder_files(folder, clip, rs, re_)
            out, ref = os_.anchor_pair(folder, clip, r.model, rs, re_, files)
            win_ok = True
        res.append(dict(trial_id=r.trial_id, stimulus=r.stimulus, stimulus_type=r.stimulus_type,
                        stored=r.mfcc_l1, recomputed=os_.mfcc_l1(out, ref), window_matches=win_ok))
res = pd.DataFrame(res)
res['rel_err'] = (res.recomputed - res.stored).abs() / res.stored
res.to_csv(OUT / 'step2_mfcc_original_scheme.csv', index=False)
print('window (Rate_Start/End) reproduced for all emulation rows:', res.window_matches.all())
print(res.groupby('stimulus_type').rel_err.describe(percentiles=[.5, .9]).to_string())
print('\nworst 8:'); print(res.sort_values('rel_err', ascending=False).head(8).to_string(index=False))
