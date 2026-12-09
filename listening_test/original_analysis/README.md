# Original analysis (record only)

This folder is the record of the analysis behind the published results, bugs included. Do not edit it.

It does not run as-is. `loss_extract_anchors.py` imports modules from the original working folder (`Utils`, `main`,
`loss_extractor`) that are not in this repository, as well as `sounddevice`. `PiecewiseFit.ipynb` (via `util.py`) reads
the raw, non-anonymised webMUSHRA result files from `../WebMushraFiles/`, which are also not included.
`test_builder.py` is the original listening-test builder; the maintained (bug-fixed) version is
`listening_test/construction/test_builder.py`.

The per-trial `trials/*/losses_with_ancs.csv` files hold the exact metric values used for the published fit. Its
results are reproduced from these files and `listening_test/mushra_all_anonymised.csv` by
[`reanalysis/step1_reproduce.py`](../../reanalysis/step1_reproduce.py); see [reanalysis/README.md](../../reanalysis/README.md).
