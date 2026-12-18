# 📁 Examples

The outputs `preprocessing.py` and `models_bench.py` wrote for one dataset, so you can see them without running anything. The folders mirror the real output layout (`PreProcessed-Datasets/`, `Model-Benchmarks/`).

All examples come from **[ds006576](https://openneuro.org/datasets/ds006576)** (OpenNeuro, loaded through EEGDash), processed by [demo.py](../demo.py). Each participant has one EEG session (64 EEG channels, 512 Hz, 62–154 min) in one of three conditions, the `group` column:

| `group` | Condition | Recordings kept | Mean length |
|---|---|---|---|
| `REM` | nap (REM group) | 19 | 121 min |
| `NREM` | nap (NREM group) | 18 | 100 min |
| `WAKE` | quiet wake | 18 | 86 min |

EEGDash indexes 67 recordings: 10 were dropped for having more than 20 % bad channels and 2 because their data file is missing on the server (see `params.json`). Settings: channels renamed `EEG_Fp1` → `Fp1`, `colin27_1020` montage, 60 Hz notch, 0.1–100 Hz band-pass, RANSAC, ICA, average reference, 256 Hz, 2 s windows.

> This is a sample: the cleaned windows and the cached embeddings are not included (tens of GB). Images are the full-resolution PNGs written by the tools.

## Contents

```
Examples/
├── assets/                                    figures made for this README (all models side by side)
├── PreProcessed-Datasets/DS006576/            ← preprocessing.py
│   ├── params.json                            settings used + the 12 dropped recordings and why
│   └── Recordings-PSDs/
│       ├── before/                            PSD + band topomaps of 65 recordings after bad-channel detection, bad channels marked
│       └── after/                             the same for the 55 recordings kept, after cleaning
│
└── Model-Benchmarks/<model>/                  ← models_bench.py (7 models; BIOT has no output, see below)
    ├── benchmark-info.json                    config, warnings, errors and status
    └── umap_plots/DS006576/
        ├── windows/                           one dot per model window
        └── avg/                               one dot per subject: embeddings z-scored, then averaged
                                               (CBraMod also has one dot per recording: avg_by_recording)
```

Every UMAP is drawn four times, one per metadata column: `group` (REM / NREM / WAKE), `subject`, `sex` and `task` (always `rest` here, so a single colour).

### PSDs (before → after)

One pair of files per recording and stage: `psd_recording_<idx>_<stage>.png` (PSD of every channel) and `psd_topomap_recording_<idx>_<stage>.png` (power per frequency band on the head). `<idx>` is the recording's position in the dataset, the same as in `params.json`.

`before/` is the raw signal after the montage and the bad-channel detection: **bad channels are grey dashed lines** (and hollow dots on the head). It also has the 10 recordings that were then dropped for too many bad channels (1, 2, 8, 11, 17, 25, 43, 44, 53, 54); the 2 recordings with a missing data file (51, 57) have no PSD.

`after/` shows the bad channels interpolated, the 60 Hz notch, the 0.1–100 Hz band-pass (its FIR roll-off ends near 125 Hz) and the resampling to 256 Hz. Recording 10 (subject 115, NREM) is a good one to start with: several bad channels before, and the alpha peak (~10 Hz) kept after.

### UMAPs

All models side by side, one dot per model window, coloured by condition:

<p align="center">
  <img src="assets/umap_windows_group_all_models.png" alt="Per-window UMAPs of the 7 models on ds006576, coloured by REM / NREM / WAKE" width="100%">
</p>

WAKE windows (light green) gather in their own region for BrainOmni, LaBraM, LUNA, EEGPT and REVE; BENDR and CBraMod mix the three conditions. REVE and EEGPT break the space into many small islands, one per recording.

| Model | `windows` | `avg` by subject | Status |
|---|---|---|---|
| BrainOmni | ✅ | ✅ | ok (input z-score) |
| BENDR | ✅ | ✅ | ok, 17 of its 19 channels (`T5`, `T6` missing) |
| CBraMod | ✅ | ✅ | ok |
| EEGPT | ✅ | ✅ | ok |
| LaBraM | ✅ | ✅ | ok, 15 s windows: fewer points |
| LUNA | ✅ | ✅ | ok (input z-score) |
| REVE | ✅ | ✅ | ok (input z-score) |
| BIOT | — | — | **error**: needs bipolar channels (see `Model-Benchmarks/biot/warnings.txt` after a run) |

What the plots show (frozen models, no fine-tuning), measured on the embeddings before UMAP (cosine distance, chance = 0.33 for `group`, 0.02 for the recording):

- **Per subject.** For most models, the 5 nearest subjects share the condition 55–65 % of the time (LaBraM 0.65, LUNA 0.60, BrainOmni and CBraMod 0.59, EEGPT 0.56, REVE 0.55); BENDR is at chance (0.35). In LaBraM's plot the WAKE subjects form a cluster of their own.
- **Per window.** REVE (0.84), EEGPT (0.66) and LaBraM (0.50) group the windows of each recording into strands; the others mix recordings (≤ 0.13). Among neighbours from *other* recordings, the condition is shared 43–53 % of the time (BENDR 0.33).
- **Caveats.** Every subject has a single recording, and the conditions also differ in length, so this does not isolate a sleep-stage effect.
