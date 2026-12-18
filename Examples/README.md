# 📁 Examples

A small, **curated sample** of what `preprocessing.py` and `models_bench.py` write to disk, so you can see the outputs without running anything. The folders mirror the real output layout (`PreProcessed-Datasets/`, `Model-Benchmarks/`).

All examples come from **[ds006576](https://openneuro.org/datasets/ds006576)** (OpenNeuro, loaded through EEGDash), processed by [demo.py](../demo.py). Each participant has one EEG session (64 EEG channels, 512 Hz, 62–154 min) in one of three conditions, the `group` column:

| `group` | Condition | Recordings kept | Mean length |
|---|---|---|---|
| `REM` | nap (REM group) | 19 | 121 min |
| `NREM` | nap (NREM group) | 18 | 100 min |
| `WAKE` | quiet wake | 18 | 86 min |

EEGDash indexes 67 recordings: 10 were dropped for having more than 20 % bad channels and 2 because their data file is missing on the server (see `params.json`). Settings: channels renamed `EEG_Fp1` → `Fp1`, `colin27_1020` montage, 60 Hz notch, 0.1–100 Hz band-pass, RANSAC, ICA, average reference, 256 Hz, 2 s windows.

> This is only a sample. A full run also writes the cleaned windows, the cached embeddings, the PSDs of every recording and UMAPs coloured by `subject`, `sex` and `task`. Images here were downscaled and stored as 256-colour PNGs to keep the repository light.

## Contents

```
Examples/
├── PreProcessed-Datasets/DS006576/            ← preprocessing.py
│   ├── params.json                            settings used + the 12 dropped recordings and why
│   └── Recordings-PSDs/
│       ├── before/                            PSD + band topomaps of recording 10 after bad-channel detection, bad channels marked
│       └── after/                             same recording after cleaning
│
└── Model-Benchmarks/<model>/                  ← models_bench.py
    ├── benchmark-info.json                    config, warnings, errors and status
    └── umap_plots/DS006576/
        ├── windows/*_label_group.png          one dot per model window, coloured by REM / NREM / WAKE
        └── avg/*_avg_by_subject_*normalized_with_z_score_label_group.png
                                               one dot per subject: embeddings z-scored, then averaged
```

### PSDs (before → after)

Recording 10 (subject 115, NREM). `before/` is the raw signal after the montage and the bad-channel detection: **bad channels are grey dashed lines** (and hollow dots on the head). `after/` shows the bad channels interpolated, the 60 Hz notch, the 0.1–100 Hz band-pass (its FIR roll-off ends near 125 Hz) and the resampling to 256 Hz. The alpha peak (~10 Hz) is kept.

### UMAPs

| Model | `windows` | `avg` by subject | Status |
|---|---|---|---|
| BrainOmni | ✅ | ✅ | ok (input z-score) |
| BENDR | ✅ | ✅ | ok, 17 of its 19 channels (`T5`, `T6` missing) |
| CBraMod | ✅ | ✅ | ok |
| EEGPT | ✅ | ✅ | ok |
| LaBraM | ✅ | ✅ | ok, 15 s windows: fewer points |
| LUNA | ✅ | ✅ | ok (input z-score) |
| REVE | ✅ | ✅ | ok (input z-score) |
| BIOT | — | — | **error**: needs bipolar channels, see its `benchmark-info.json` |

What the plots show (frozen models, no fine-tuning), measured on the embeddings before UMAP (cosine distance, chance = 0.33 for `group`, 0.02 for the recording):

- **Per subject.** For most models, the 5 nearest subjects share the condition 55–65 % of the time (LaBraM 0.65, LUNA 0.60, BrainOmni and CBraMod 0.59, EEGPT 0.56, REVE 0.55); BENDR is at chance (0.35). In LaBraM's plot the WAKE subjects form a cluster of their own.
- **Per window.** REVE (0.84), EEGPT (0.66) and LaBraM (0.50) group the windows of each recording into strands; the others mix recordings (≤ 0.13). Among neighbours from *other* recordings, the condition is shared 43–53 % of the time (BENDR 0.33).
- **Caveats.** Every subject has a single recording, and the conditions also differ in length, so this does not isolate a sleep-stage effect.
