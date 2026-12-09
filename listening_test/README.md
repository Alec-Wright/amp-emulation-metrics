# Listening test

Ratings are in long format, one row per participant × trial × stimulus. Participants are identified only by `participant_id` (P01–P35) and test `site`. Key stimuli by `(trial_id, stimulus)`: every reference is named `reference`, and GANAMP-devClean clip 4 appears in both `trial_20` and `trial_23` with two emulations and both anchors in common. A stimulus name `C{folder_name}-{model}-{clip_id}` matches the rows of `original_analysis/trials/<trial_id>/losses_with_ancs.csv`.

| Path | Contents | Preprocessing |
|---|---|---|
| `listening_test/mushra_all_anonymised.csv` | Long-format MUSHRA ratings: 35 participants from 3 sites, 30 trials, each with a reference, 3 emulations and 2 anchors. `excluded` marks the 12 listeners removed because they rated the reference below 90 in more than 15 % of trials. With the reference removed, 150 stimuli × 23 listeners remain; the fit target is the per-stimulus median. | — |
| `listening_test/original_analysis/` | Original analysis code (`PiecewiseFit.ipynb`, `util.py`, `test_builder.py`, `loss_extract_anchors.py`) and per-trial `losses_with_ancs.csv`, the exact metric values behind the published fit. Kept as a record; do not edit. It does not run as-is (see its [README](original_analysis/README.md)). | Original mixed scheme |
| `listening_test/construction/` | How the test was built. `make_mushra.py` runs `sample_clips.py` (trial sampling with `greedy_algo.py`), `test_builder.py` (writes the test audio; the maintained, bug-fixed version of `original_analysis/test_builder.py`) and `web_mushra_maker.py` (webMUSHRA config). Run from the repo root: `python listening_test/construction/make_mushra.py`. Also the corpus subsets used for the demo page and the sampling: `clip_metadata_licensed.csv`, `clip_metadata_licensed_not_in_listening_test.csv`, `clip_metadata_removed_listening_test_examples.csv` (379, 330 and 49 rows) and `sampled_clips_Final.csv` (the 30 sampled trials). | — |

Anchors are the windowed reference low-passed with a 4th-order Butterworth filter at 1 kHz or 2 kHz.
