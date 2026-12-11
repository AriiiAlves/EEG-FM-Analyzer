# 📁 Examples

A small, **curated sample** of what `preprocessing.py` and `models_bench.py` write to disk, so you can see the outputs without running anything. The folders mirror the real output layout (`PreProcessed-Datasets/`, `Model-Benchmarks/`).

All examples use **two recordings** of **[BNCI2014_001](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_001.html)** (BCI Competition IV 2a, loaded through MOABB): motor imagery of the **left hand**, **right hand**, **feet** and **tongue**, 22 EEG + 3 EOG channels at 250 Hz. Both recordings are from subject 1, one from each session (recorded on different days):

| Recording | Session | Run | Bad channels | Length |
|---|---|---|---|---|
| `recording_0` | `0train` | 2 | none | 387 s (193 windows of 2 s) |
| `recording_1` | `1test` | 0 | `C6` (interpolated) | 387 s (193 windows of 2 s) |

They were chosen as **good quality**: a bad-channel check of the 12 runs of subject 1 found at most 2 bad channels out of 22 in every run. The demo settings were used ([demo.py](../demo.py): 0.1–75 Hz, 50/60 Hz notch, RANSAC, ICA, 256 Hz, 2 s windows, average reference), on CPU.

> This is only a sample. A full run also writes the cleaned windows, the cached embeddings, UMAPs coloured by `run` and `subject`, and the per-recording / per-subject event UMAPs. Images here were downscaled and stored as 256-colour PNGs to keep the repository light.

## Contents

```
Examples/
├── PreProcessed-Datasets/BNCI2014_001/        ← preprocessing.py
│   ├── params.json                            settings used (no recording dropped)
│   ├── BNCI2014_001_inspection.txt            inspect_dataset() report of the 2 raw recordings
│   └── Recordings-PSDs/
│       ├── before/                            PSD + band topomaps after bad-channel detection, bad channels marked
│       └── after/                             same recordings after cleaning
│
└── Model-Benchmarks/<model>/                  ← models_bench.py
    ├── benchmark-info.json                    config, warnings, errors and status
    └── umap_plots/BNCI2014_001/windows/
        ├── *_label_session.png                one dot per window, coloured by session (day)
        └── *_label_event.png                  windows inside a trial, coloured by imagined movement
```

### PSDs (before → after)

Each recording has a PSD plot and a topomap per frequency band (delta, theta, alpha, beta, gamma).

`before/` is the raw signal after the montage, the unit conversion and the bad-channel detection. **Bad channels are drawn as grey dashed lines** (and hollow dots on the head): `C6` in `recording_1`. The recordings already come with a 50 Hz notch from the amplifier.

`after/` shows the effect of the cleaning: `C6` interpolated, the 50/60 Hz notch, the 0.1–75 Hz band-pass, ICA (2 EOG components removed in each recording, using the 3 EOG channels), the average reference and the resampling to 256 Hz. Interpolated channels stay marked, so `C6` is still grey: below ~40 Hz it follows the other channels. Above, it has more power, because `C6` is at the edge of this 22-channel montage and the spline *extrapolates* it, which amplifies the independent noise of its neighbours (see [DEVELOPMENT.md](../Docs/DEVELOPMENT.md), preprocessing limitations).

### UMAPs

| Model | `session` | `event` | Status |
|---|---|---|---|
| BrainOmni | ✅ | ✅ | ok (z-score) |
| BENDR | ✅ | ✅ | ok |
| CBraMod | ✅ | ✅ | ok |
| EEGPT | ✅ | ✅ | ok |
| LaBraM | ✅ | ✅ | ok, but only ~50 points: it needs 15 s windows, each spanning several trials |
| LUNA | ✅ | ✅ | ok (z-score) |
| REVE | ✅ | ✅ | ok (z-score) |
| BIOT | — | — | **error**: needs bipolar channels, see its `benchmark-info.json` |

What the plots show (frozen models, no fine-tuning):

- **Session.** REVE splits the two sessions into two groups (91 % of each window's 10 nearest neighbours, by cosine distance on the embeddings, are from its own session), EEGPT and LaBraM partly (69 %, 65 %). BrainOmni, BENDR, CBraMod and LUNA mix them (51–57 %, 50 % = chance). With one recording per session, this can't tell a day effect from any other difference between the two recordings (e.g. `C6` is interpolated only in `recording_1`).
- **Event.** EEGPT partly groups the imagined movements (most `right_hand` windows at the top, `tongue` at the bottom; `feet` and `left_hand` mixed). The other models mix the four classes. Two recordings of one subject are too few to read more into it.

The `avg` / `median` / `std` views (one point per recording or subject) are **not** drawn: two recordings give 2 points (1 per subject), and a UMAP needs at least 3.
