# 📁 Examples

A small, **curated sample** of what `preprocessing.py` and `models_bench.py` write to disk, so you can see the outputs without running anything. The folders mirror the real output layout (`PreProcessed-Datasets/`, `Model-Benchmarks/`).

All examples use **[ds006576](https://openneuro.org/datasets/ds006576)** (REM sleep and memory, 64-channel EEG, one resting recording per subject), where each subject belongs to a group: **WAKE**, **REM** or **NREM**.

> This is only a sample. A full run writes far more files (one PSD pair per recording, 28 UMAPs per model and dataset, the cleaned windows and the cached embeddings). Images here were downscaled and stored as 256-colour PNGs to keep the repository light.

## Contents

```
Examples/
├── PreProcessed-Datasets/DS006576/            ← preprocessing.py
│   ├── params.json                            settings used + dropped recordings and why
│   ├── ds006576_inspection.txt                inspect_dataset() report (excerpt: overview + first recording)
│   └── Recordings-PSDs/
│       ├── before/                            PSD + band topomaps before cleaning
│       └── after/                             same recordings after cleaning (dropped ones have none)
│
└── Model-Benchmarks/<model>/                  ← models_bench.py
    ├── benchmark-info.json                    config, warnings, errors and status (DS006576 entry only)
    └── umap_plots/DS006576/
        ├── windows/   *_windows_*label_group.png         one dot per window
        └── avg/       *_avg_by_subject_*label_group.png  one dot per subject (mean embedding)
```

### PSDs (before → after)

Three recordings. Each has a PSD plot and a topomap per frequency band (delta, theta, alpha, beta, gamma).

| Recording | Subject | Group | `before/` | `after/` |
|---|---|---|---|---|
| `recording_4` | 108 | REM | ✅ | ✅ |
| `recording_6` | 110 | WAKE | ✅ | ✅ |
| `recording_8` | 112 | REM | ✅ | — dropped |

`before/` is the raw signal after the montage and unit conversion. `after/` shows the effect of bad-channel interpolation, the 50/60 Hz notch, the 0.1–75 Hz band-pass and the resampling to 256 Hz (see `params.json`).

`recording_8` is an example of a **dropped recording**: it had more bad channels than `bad_ch_tolerance` allows, so it was never cleaned and has no `after/` plot. The reason is saved in `params.json["dropped"]["recording_8"]`.

### UMAPs

| Model | `windows/` | `avg/` (by subject) | Status |
|---|---|---|---|
| BrainOmni | ✅ | ✅ | ok (z-score) |
| CBraMod | ✅ | ✅ | ok |
| EEGPT | ✅ | ✅ | ok |
| LaBraM | ✅ | ✅ | ok |
| LUNA | ✅ | ✅ | ok (z-score) |
| REVE | ✅ | ✅ | ok (z-score) |
| BIOT | — | — | **error**: needs bipolar channels, see its `benchmark-info.json` |

Only the plots coloured by **group** are kept. A full run also colours by `sex`, `subject` and `task`, and draws `median` / `std` and `by_recording` views (in ds006576 every subject has a single recording, so `by_recording` and `by_subject` are the same).
