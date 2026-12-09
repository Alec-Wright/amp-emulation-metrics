# Corpus metrics, audio and embeddings

Extraction code for every metric in the paper, applied to the full corpus. To score your own clips, use `ampsim`
instead (see the [main README](../README.md)). Run the scripts from the repo root, embeddings first:

```bash
python metrics/extract_embeddings.py   # VGGish, PANN, CLAP, EnCodec -> deep_emb_indepnorm/
python metrics/extract_metrics.py      # all metrics -> metrics/metrics_indepnorm.csv
```

| Path | Contents | Preprocessing |
|---|---|---|
| `metrics/extract_embeddings.py`, `metrics/extract_metrics.py` | Corpus extraction scripts (`--help` for options). | New (`ampsim.score`) |
| `metrics/losses.py`, `metrics/misc.py` | Metric implementations (`LossApplicator`) and helpers; `misc.trim_and_preproc` is the original preprocessing, kept for reproducibility. | — |
| `metrics/extras/` | Optional metrics, imported lazily by `losses.py` and disabled in `extract_metrics.py`: `JTFSLoss.py` (JTFS; needs kymatio) and `psyacloss/` (psychoacoustic loss, vendored from TUIlmenauAMS/Python-Audio-Coder under MIT; see its README). | — |
| `metrics/metrics.csv` | Published metrics for the corpus pairs (569 rows, 31 folders). | Original: reference gain applied to the emulation |
| `metrics/metrics_indepnorm.csv` | Not yet generated: `extract_metrics.py` output for the full corpus. | New |
| `FullCorpus/AudioExamples/` (not in git) | Emulation and `REF-*` audio per folder, `clip_metadata.csv` (596 rows), and the published embeddings in `*/deep_emb/`. Mixed rates: 741 files at 44.1 kHz, 70 at 48 kHz, 24 at 192 kHz. | — |
| `deep_emb_indepnorm/` | Not yet generated: `extract_embeddings.py` output for the full corpus. | New, native model rates |

The corpus subsets used for the demo page and listening-test sampling (`clip_metadata_*.csv`, `sampled_clips_Final.csv`)
are in [`listening_test/construction/`](../listening_test/construction/).
