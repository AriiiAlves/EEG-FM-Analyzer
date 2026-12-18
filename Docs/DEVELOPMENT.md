# Development notes

Internals of `preprocessing.py` and `models_bench.py`: how they are built, why, and where they can break. For usage, see the [README](../README.md).

## Contents

- [Environment](#environment)
- [Preprocessing internals](#preprocessing-internals)
  - [Full pipeline](#full-pipeline)
  - [Parallel processing](#parallel-processing)
  - [Private methods](#private-methods)
  - [`params.json`](#paramsjson)
  - [Detailed output layout](#detailed-output-layout)
  - [Preprocessing limitations](#preprocessing-limitations)
- [Benchmark internals](#benchmark-internals)
  - [Full flow](#full-flow)
  - [Model input attributes](#model-input-attributes)
  - [`verify_windows` checks](#verify_windows-checks)
  - [Channel matching](#channel-matching)
  - [`benchmark-info.json`](#benchmark-infojson)
  - [Warnings log](#warnings-log)
  - [Cache and file names](#cache-and-file-names)
  - [UMAP subprocess](#umap-subprocess)
  - [Report internals](#report-internals)
  - [Adding a new model](#adding-a-new-model)
  - [Benchmark limitations](#benchmark-limitations)

---

## Environment

- **Python 3.12**. `requirements.txt` pins only the **direct** dependencies (torch 2.14, braindecode 1.8.1, MNE 1.13.2, eegdash 0.9.1, moabb 1.7.2, pyprep 0.9.0, umap-learn, reportlab, …); pip resolves the rest per platform. Don't replace it with a `pip freeze`: that pins Linux-only CUDA wheels (`nvidia-*`, `triton`, `cuda-toolkit`) and breaks installs on Windows, macOS and CPU-only machines.
- **torch** from PyPI brings CUDA 13 on Linux and is CPU-only on Windows/macOS. Other builds (CPU, CUDA 12.6) come from the PyTorch index and must be installed **before** `requirements.txt` (see the README). `torchaudio` is only needed by braindecode; 2.11 is its last release.
- **BrainOmni** is not on PyPI. Its source is vendored in [`Models/BrainOmni/`](../Models/BrainOmni/) and `models_bench.py` adds that folder to `sys.path`. Upstream pins CUDA 12.4 / torch 2.5.1; this project runs it on `requirements.txt`. Upstream's `model_utils/vq.py` imports `deepspeed.comm`; it was switched to `torch.distributed` (same API, only used for multi-GPU training) so inference doesn't need deepspeed. The vendored `trainer.py` files still import deepspeed: `pip install deepspeed` only if you train BrainOmni.
- All other weights come from Hugging Face via Braindecode (HF cache). BrainOmni weights and the REVE position bank go to `Model-Benchmarks/<model>/ckpt_collection/`.
- `DatasetManager(data_dir="./data")` creates `data_dir` (downloads/cache: EEGDash `cache_dir`, MOABB download dir) and `./PreProcessed-Datasets`, relative to the **current working directory**. `demo.py` uses `data_dir="D:/data"` (ds006576 is ~52 GB).
- **Slow imports:** with `.venv` on a network drive, importing torch/MNE/braindecode/eegdash/moabb takes minutes. `demo.py` imports both tools at the top (torch included); each preprocessing worker also re-imports its libraries, and montage detection reads the first recording before workers start.
- **EEGDash companion files:** for a BrainVision `.vhdr`, EEGDash tries to download `.eeg`, `.vmrk` **and** `.dat` (`_COMPANION_FILES` in `eegdash/dataset/bids_dataset.py`) and logs a warning when one doesn't exist. `demo.py` mutates that dict in place (`_COMPANION_FILES[".vhdr"] = [".eeg", ".vmrk"]`); `base.py` imports the same object, so the change applies everywhere.
- **Long runs on Windows over SSH:** Git Bash's tmux is an MSYS port; on 2026-12-17 its server died a few minutes after the SSH connection timed out (other timeouts didn't kill it). Keep a log file (`tee`) for unattended runs.

---

## Preprocessing internals

### Full pipeline

```
preprocess_and_window()                                   (main process)
 │
 ├─ channels_treatment is None? ──► use __default_ch_treatment (returns raw unchanged)
 ├─ no montage set? ──► __investigate_montage on the first recording (may ask with input())
 ├─ params.json already exists?
 │      settings equal (n_jobs ignored) ──► keep its "dropped" entries
 │      settings differ ──► prints a saved-vs-new table and asks (input()):
 │           y ─► use the SAVED settings (keeps "dropped")
 │           n ─► use the NEW settings, overwrite=True, forget "dropped" (everything is reprocessed)
 ├─ write PreProcessed-Datasets/<output_dir>/params.json
 │
 └─ joblib.Parallel(n_jobs, mmap_mode='c') over every recording (record_idx = position in the dataset):
      _process_single_subject()                           (worker processes)
       │
       ├─ already saved? (PreProcessed-EEG/<record_idx>/description.json) ──► skip unless overwrite
       ├─ "recording_<record_idx>" in params.json["dropped"]?             ──► skip unless overwrite
       │
       ├─ STAGE 1 ──────────────────────────────────────────────────────────────
       │   1. channels_treatment(raw)        user function (rename / drop channels)
       │   2. __investigate_montage          apply the montage chosen above
       │   3. __verify_montage               every EEG channel needs a valid 3D position
       │   4. __apply_multiplier             unit conversion (e.g. µV -> V), skipped if 1.0
       │   5. __auto_detect_bads             PREP on a copy -> raw.info["bads"]          (skipped if skip_cleaning)
       │   6. __psd_gen (before)             PSD + topomap PNGs of the raw signal, bads marked
       │
       ├─ bad channels > bad_ch_tolerance × n_EEG?
       │      yes ─► __record_dropped("Too many bad channels") ─► return False
       │
       ├─ STAGE 2 ──────────────────────────────────────────────────────────────
       │   7. __interpolate_bads_if_any      spherical-spline interpolation of bads
       │   8. __notch_filter(notch_freqs)    FIR notch at the power line frequencies     (skipped if skip_cleaning)
       │   9. filter(l_freq, h_freq)         FIR band-pass (firwin)                      (skipped if skip_cleaning)
       │  10. __eliminate_artifacts          ICA/SSP with EOG/ECG, else ICLabel          (skipped if skip_cleaning)
       │  11. __drop_aux_channels            keep only EEG channels
       │  12. __define_reference             CAR or custom reference channels
       │  13. resample(down_freq)
       │  13b. __align_epochs_to_windows     epoched recordings only: crop each epoch to whole windows, label them
       │  14. __psd_gen (after)              PSD + topomap PNGs of the clean signal
       │
       ├─ create_fixed_length_windows        non-overlapping windows, last partial dropped
       ├─ windows.save(offset=record_idx)    written straight to disk, in folder <record_idx>/
       │
       ├─ on any exception ─► __record_dropped("Processing error") ─► return False
       └─ finally: free memory (del, record.raw = None, gc.collect())
 │
 └─ print "Finished Processing. Succesfully processed subjects: X/N"   (X and N count recordings)
```

**Epoched recordings (step 13b).** EEGDash loads an epoched EEGLAB file as one raw: epochs joined end to end, with a zero-duration annotation at each epoch start. Step 13b crops the end of each epoch to a whole number of windows and stretches each annotation over its epoch, so every window carries the epoch label (`PostClosed` / `PostOpen` in ds006923). Each epoch loses less than one window (none when its length is a multiple of `window_size`; 50 s at 256 Hz = 25 × 512). Continuous recordings are untouched. Before any processing, `warn_if_epoched` emits an `EpochedRecordingWarning` for these recordings (detected by `"Converted from N epochs"` in `info["description"]`, see the README).

### Parallel processing

`_process_single_subject` runs once per recording through `joblib.Parallel(n_jobs, backend='loky')`. Each worker is a separate process with its own **copy** of the `DatasetManager` and arguments.

- **`n_jobs=1`** runs sequentially in the main process.
- **Montage:** workers can't call `input()` and don't share state, so the montage is detected **once in the main process** from the first recording before workers start.
- **`mmap_mode='c'`:** joblib passes large arrays as read-only memmaps by default. In-memory datasets (MOABB) would then fail at the first in-place MNE op (`assignment destination is read-only`). Copy-on-write keeps arrays shared and copies only on write.
- **`params.json` lock:** reads/writes go through a `FileLock` (`params.json.lock`), so concurrent drops don't overwrite each other. Only that block is serialized. The lock file is created before the workers and deleted at the end (even after an error).
- **Dataset not pickled per task:** `self.dataset` is set to `None` while workers run, then restored.
- **Pickling rule:** everything sent to workers must be picklable. Hence `_process_single_subject` has one underscore and `__default_ch_treatment` is a `@staticmethod` (name-mangled `__methods` can't be pickled). User `channels_treatment` functions must be module-level (no nested lambdas).

### Private methods

Name-mangled (`__name`) except `_process_single_subject`. Step numbers refer to the [full pipeline](#full-pipeline).

| Method | Step | Behaviour |
|---|---|---|
| `__default_ch_treatment(raw)` (static) | 1 | Returns `raw` unchanged |
| `__investigate_montage(raw)` | 2 | If `self.montage` is set, applies it. Else tests every MNE built-in montage containing all EEG names: one match → applied and stored; several → `input()`; none → prints missing channels per montage and raises `AssertionError` |
| `__verify_montage(raw)` | 3 | `AssertionError` if any EEG channel's `loc[:3]` is NaN or all zeros (usually a name the montage doesn't know) |
| `__apply_multiplier(raw, v)` | 4 | If `v != 1.0`: `raw.apply_function(lambda x: x * v, channel_wise=False)`. Scales all data channels (bads included), not stim/misc |
| `__auto_detect_bads(raw, ransac, notch_freqs)` | 5 | PREP order (Bigdely-Shamlo et al. 2015) with `pyprep.PrepPipeline(raw.copy(), {ref_chs: eeg, reref_chs: eeg, line_freqs}, montage, ransac, random_state=42)`: `remove_line_noise()` (detrend + multitaper `spectrum_fit` notch at `notch_freqs` and every harmonic below Nyquist; skipped if `notch_freqs` is empty) → `robust_reference(interpolate_bads=False)` (iterative robust average reference, up to 4 rounds, then one detection relative to it). Keeps `prep.raw_eeg.info['bads']` (bad after robust referencing + unusable NaN/flat) in `raw.info['bads']`; the signal is not modified. Each `NoisyChannels` round runs NaN/flat, deviation, HF noise, correlation and SNR checks (+ RANSAC), with its own detrend below 1 Hz. Copies the recording, so RAM per worker roughly doubles while it runs |
| `__psd_gen(raw, sub_id, record_idx, group, output_dir, sub_dir)` | 6, 14 | `raw.compute_psd()` → `psd_recording_<idx>_<sub_dir>.png` and `psd_topomap_recording_<idx>_<sub_dir>.png` at 150 dpi. Bads are included and marked ("before": the ones found in step 5; "after": the same channels, interpolated). Title shows recording, subject and `group` |
| `__interpolate_bads_if_any(raw)` | 7 | Spherical spline, `reset_bads=False` (bads stay marked for the "after" PSD) |
| `__notch_filter(raw, freqs)` | 8 | Keeps freqs below Nyquist, then FIR `firwin` zero-phase notch at the original rate |
| `__eliminate_artifacts(raw, run, ica)` | 10 | Returns if `run=False`, or if `ica=False` and there are no `eog`/`ecg` channels. Unmarks the (already interpolated) bads while it runs, so they are cleaned too, then marks them again. `n_components` = numerical rank of the EEG covariance of the fit copy (`mne.compute_rank`). With EOG/ECG: FastICA fitted on a 1 Hz high-passed copy, `find_bads_eog` / `find_bads_ecg`. Without them: raw set to average reference, extended Infomax fitted on a 1–100 Hz copy, `mne_icalabel.label_components(method="iclabel")`, components not labeled `brain`/`other` excluded. ICA applied to the original. SSP: one EEG projector each for EOG and ECG |
| `__drop_aux_channels(raw)` | 11 | Drops every non-EEG channel |
| `__define_reference(raw, ref_channels)` | 12 | `[]` → average. Else checks channels exist and are EEG, re-references to their mean, drops them. Unmarks the (already interpolated) bads while it runs, so they are re-referenced and part of the average, then marks them again |
| `__align_epochs_to_windows` | 13b | See above |
| `__record_dropped(output_dir, rec_key, info)` | — | Under the lock: reads `params.json`, sets `dropped[rec_key] = info`, writes back |
| `__print_section`, `__print_value`, `__print_dataframe`, `__safe_getattr`, `__inspect_raw`, `__inspect_epochs` | — | Formatting helpers for `inspect_dataset()` |
| `_process_single_subject(record, ..., record_idx)` | all | One **recording** (name is historical): skip checks → wrap in own `BaseConcatDataset` → stage 1 → tolerance → stage 2 → `create_fixed_length_windows(stride=window_size, on_last_window='drop', preload=True)` → `windows.save(path, offset=record_idx)` → `True`/`False`. `finally` frees memory |

**Stage 2 order.** Steps 7–10 follow the [BESA EEG pipeline](https://brainhygienelab.wixsite.com/brain-hygiene-lab/copy-of-eeg-pipeline-1): bad channels → filtering → ICA. Consequences:

- **Interpolated channels are re-referenced too.** `set_eeg_reference` only re-references EEG channels *not* in `info["bads"]`, so `__define_reference` also unmarks them while it runs. Otherwise they would keep the recording's original reference: more power than their neighbours and a low correlation with them (C6 in BNCI2014_001: +10 dB at 60–80 Hz, correlation with C4 0.36 instead of 0.81).
- **Interpolated channels go through ICA/SSP.** MNE fits and applies ICA, and applies SSP projectors, only to channels *not* in `info["bads"]`. Bads stay marked after step 7 (`reset_bads=False`), so `__eliminate_artifacts` unmarks them while it runs. Otherwise the interpolated channels would keep the blinks/heartbeats copied from their neighbours.
- **ICA rank.** Interpolated channels are linear combinations of the good ones, and the average reference removes one more dimension, so the data has rank `n_good_EEG` (or `n_good_EEG - 1`). `n_components` is this rank, estimated from the eigenvalues of the covariance: one component per independent source, never more (extra components would fit noise and make the unmixing ill-conditioned).
- **Filters before ICA.** The decomposition sees data without line noise or out-of-band activity. ICA is still fitted on a 1 Hz high-passed copy (matters when `l_freq < 1`).
- **Aux channels dropped after ICA (step 11):** `find_bads_eog` / `find_bads_ecg` / SSP need them. Notch and band-pass therefore also filter EOG/ECG, which is harmless.
- **Re-reference after ICA (step 12), unlike BESA (which re-references first):** with average reference the mean is computed after the bad channels are rebuilt and artifacts removed; with custom reference channels, they are clean before being subtracted and dropped. The reference is linear, so its position relative to the filters doesn't change the result.

### `params.json`

```json
{
    "l_freq": 0.1, "h_freq": 75, "down_freq": 256, "bad_ch_tolerance": 0.2,
    "ransac": true, "ica": true, "window_size": 512, "n_jobs": 4, "ref_channels": [],
    "montage": "colin27_1020", "treat_artifacts": true, "value_multiplier": 1.0, "notch_freqs": [50, 60],
    "dropped": {
        "recording_35":  {"subject": 3, "reason": "Too many bad channels",
                          "bad_channels": ["C5", "C4", "FC3", "C6", "FC4"], "n_bad_channels": 5, "n_total_channels": 22},
        "recording_142": {"subject": 142, "reason": "Processing error", "error": "..."}
    }
}
```

- `montage` is the one actually used (including auto-detected).
- `n_jobs` is saved but ignored when comparing settings.
- A corrupted `params.json` stops the run with a JSON error, so `dropped` is never silently lost.
- Legacy files keyed `dropped` by subject id (`"105"`): those keys match nothing, so the recordings are retried once and re-dropped under `recording_<idx>`.
- After fixing a bug that failed many recordings, remove the entries with that `error` and keep the "Too many bad channels" ones.

### Detailed output layout

```
./PreProcessed-Datasets/<output_dir>/
├── params.json
├── params.json.lock                         ← only while running
├── <dataset_name>_inspection.txt            ← only if inspect_dataset() was called
├── PreProcessed-EEG/
│   └── <record_idx>/
│       ├── <record_idx>-raw.fif             ← preprocessed signal (keeps annotations)
│       ├── metadata_df.pkl                  ← window start/stop indices
│       ├── description.json                 ← subject, session, run... (marks the recording as done)
│       └── *_kwargs.json                    ← Braindecode window/preprocessing kwargs
└── Recordings-PSDs/{before,after}/
    ├── psd_recording_<record_idx>_<before|after>.png
    └── psd_topomap_recording_<record_idx>_<before|after>.png
```

`record_idx` = position in `self.dataset.datasets`. Folder, PSD names and `dropped` key all use it.

### Preprocessing limitations

| # | Issue | Where |
|---|---|---|
| 1 | Montage auto-detection and the settings-changed prompt use `input()`; 10-20 names always match several montages (`colin27_*`, `fsaverage_*`, `spherical_*`) | `__investigate_montage`, `preprocess_and_window` |
| 2 | Montage detected from the **first** recording only, reused for all; detection loads that recording in the main process | `preprocess_and_window` |
| 3 | `self.montage` persists between calls: reusing one manager applies the first dataset's montage | `preprocess_and_window` |
| 4 | Recordings identified by position. `subject_limit` keeps a prefix (safe), but reordering/filtering the dataset misaligns folders and `dropped` keys | `_process_single_subject` |
| 5 | `subject_limit` counts recordings, not subjects | loaders |
| 6 | Any exception drops the recording, including transient I/O / download errors | `_process_single_subject` |
| 7 | The final count includes skipped recordings and counts recordings, not subjects | `preprocess_and_window` |
| 8 | `_process_single_subject`'s `montage` argument is unused (`self.montage` is used) | `_process_single_subject` |
| 9 | EOG/ECG typed as `eeg` → step 10 uses ICLabel instead of the EOG/ECG channels, and the montage check may fail on them | `__eliminate_artifacts` |
| 10 | Nothing checks units during preprocessing; `models_bench.py` only warns afterwards (median \|x\| > 1e-3) | `__apply_multiplier` |
| 11 | Epoched recordings are processed as one joined raw: filters/ICA run across the artificial joins and all events share one recording | `__align_epochs_to_windows` |
| 12 | Bad channels at the edge of a sparse montage are *extrapolated*: the spherical spline uses large positive and negative weights, which amplify the independent noise of the neighbours (C6 or C5 in the 22-channel BNCI2014_001 montage: Σw² ≈ 3.8, +6 dB; Cz: Σw² ≈ 0.55). They show more high-frequency power than the other channels in the "after" PSD | `__interpolate_bads_if_any` |
| 13 | PREP detection runs `NoisyChannels` several times (robust-reference rounds + final), each with RANSAC if enabled: several times slower than a single detection (≈ 1 min per 5 min of 64-channel data at 512 Hz on CPU) | `__auto_detect_bads` |

> **TODO (epoched data / events):** split epoched recordings by annotation/event into separate files *before* preprocessing, so each event goes through the pipeline on its own and ends up in its own window(s). This removes the artificial joins and lets the models distinguish events cleanly. Today the code only warns (`EpochedRecordingWarning`, emitted by `warn_if_epoched` at the start of `_process_single_subject`) and windows inside each epoch.

---

## Benchmark internals

### Full flow

```
BenchModel(windows_path, ds_name)
 │
 ├─ load_concat_dataset(windows_path, preload=False)   lazy: one entry per recording
 ├─ verify_windows()                                   report ─► benchmark-info.json (entry of <DS> reset)
 │                                                     errors ─► ValueError, before loading the model
 └─ load_model() ─► .to(device) ─► .eval()

use_latent_space(mode, limit=0, z_score=None, group_by="recording", norm_embeddings=True)
 │
 ├─ encode_windows(limit)          cached in latent_space_collection/<DS>/ (runs the model only once)
 │   └─ for each recording:
 │        select_channels(ch_names)                    model specific (default: all channels)
 │        __prepare(window_ds, picks, sfreq)           all windows of the recording:
 │          ├─ WINDOW_SIZE is None:  resample each window to SFREQ
 │          └─ WINDOW_SIZE is set:   join the windows ─► resample once ─► split in WINDOW_SIZE
 │          ├─ × V_TO_MODEL                            Volts ─► model units
 │          └─ z-score per channel (if z_score)
 │        embed(batch) in batches of batch_size        model specific ─► [batch, latent_dim]
 │   returns (window embeddings, recording index of each window)
 │
 ├─ mode == "windows" / "windows-detailed" ─► one point per window (no normalization)
 ├─ norm_embeddings (aggregated modes only): z-score each latent dimension over ALL windows of all recordings
 │     (x − mean) / std, std == 0 ─► dimension set to 0 + warning; the cached embeddings stay raw
 └─ avg / median / std over the windows of each group ─► one point per group ─► saved to latent_space_collection

umap(overwrite=False)
 ├─ < 3 points ─► warning, no UMAP;  NaN/Inf embeddings ─► ERROR in warnings.txt (UMAP still runs)
 ├─ labels = description of each point's recording; all-N/A columns skipped
 │     group_by="subject": only columns constant inside each subject
 ├─ existing plots skipped; no UMAP fit if all exist
 ├─ UMAP(cosine) ─► one scatter per label                     umap_plots/<DS>/<mode>/
 └─ windows modes ─► __events_umap()
       __window_events(): annotation under each window centre, "misc" if none
       misc dropped, then: all recordings / per recording / per subject
```

- `use_latent_space` sets `final_features` `[N_points, latent_dim]` and `subject_ids`. Despite the name, `subject_ids` holds a **recording index** per point (the window's recording, or a representative recording of the group, whose metadata labels the point).
- Window times for events are rebuilt from the first window's start and the model window duration, so they stay correct after regrouping.
- Resampling uses `scipy.signal.resample_poly` (polyphase FIR with anti-aliasing).
- Input z-score (`z_score`): per channel per window, `eps = 1e-12` (safe for Volts).
- Embeddings z-score (`norm_embeddings`): per latent dimension, statistics over every window of the dataset (`std` with `unbiased=False`). Statistics are per dataset and per call, so the normalized spaces of two datasets are not on the same scale.
- `@logs_python_warnings` wraps `__init__`, `use_latent_space` and `umap` (see [Warnings log](#warnings-log)).

### Model input attributes

| Attribute | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | — | Output folder name |
| `SFREQ` | `None` | Target rate; `None` = keep |
| `WINDOW_SIZE` | `None` | Samples per model window after resampling; `None` = keep preprocessed windows |
| `MIN_CHANNELS` | `1` | Minimum usable channels after `select_channels` |
| `REQUIRES_POSITIONS` | `False` | Every used channel needs a valid 3D position |
| `V_TO_MODEL` | `1.0` | Volts → model units (`1e6` µV, `1e4` 100 µV, `1e3` mV) |
| `Z_SCORE` | `False` | Default z-score |
| `model_channels()` | `None` | Classmethod: known channel names (`None` = any) |

Regrouping, for a recording with 3 windows × 50 samples:

| `WINDOW_SIZE` | Model windows | Dropped |
|---|---|---|
| `25` | 6 | 0 |
| `75` | 2 | 0 |
| `100` | 1 | last 50 samples |

### `verify_windows` checks

| Check | Result |
|---|---|
| Recording with no windows | error |
| Fewer usable channels than `MIN_CHANNELS` | error |
| Recording shorter than one `WINDOW_SIZE` after resampling | error |
| `REQUIRES_POSITIONS` and a channel with NaN/zero position | error |
| Unknown channels dropped / model channels missing | warning (once per channel set) |
| Rate ≠ `SFREQ`, window ≠ `WINDOW_SIZE` | warning (will be adapted) |
| Mixed rates / window sizes across recordings | warning |
| First window median \|x\| > 1e-3 | warning (not Volts?) |

Logs every warning/error with `log_warning` (terminal + `warnings.txt`), resets the dataset's `benchmark-info.json` entry, raises `ValueError` on any error.

### Channel matching

| Method | Description |
|---|---|
| `model_channels()` (classmethod) | Accepted names in model order. Overridden by LaBraM, BENDR, BIOT, EEGPT |
| `expected_channels()` (classmethod) | Prints and returns `model_channels()` |
| `match_model_channels(ch_names)` | `{recording idx: model idx}` (case-insensitive). Logs dropped/missing channels once per channel set (`warnings.txt` and `benchmark-info.json`) |

Model-specific embedding details:

- **BrainOmni:** `model.encode(x, pos, sensor_type)`, positions + zero orientation, `sensor_type = 0`. Tokenizer uses 512-sample windows with 25% overlap and zero-pads shorter input.
- **LaBraM:** position/temporal embeddings fixed to 15 patches of 200 → exactly 3000 samples. Channels outside `LABRAM_CHANNEL_ORDER` dropped.
- **CBraMod:** convolutional positional encoding, any number of 200-sample patches.
- **BENDR:** encoder downsamples by 96 (any length ≥ 96). `SCALE` channel uses the TUEG range (±3276.8 µV, `MAX_SCALE = 6553.6`) as a DN3 approximation; the only place `V_TO_MODEL` matters.
- **BIOT:** encoder forward rebuilt so each channel gets the embedding of its **BIOT position**, not its index in `x`.
- **EEGPT:** called with the matched channel ids (`chan_proj_type="none"`).
- **REVE:** patches of 200, stride 180; 2000 samples = 11 patches exactly. Position bank at `REVE_POSITIONS_PATH`.
- **LUNA:** forward up to the temporal-encoder latent `[batch, n_patches, n_queries × embed_dim]`.

### `benchmark-info.json`

`update_benchmark_info(ds_name, config=None, warnings=(), errors=(), reset=False)` (classmethod, so `demo.py` can log a model that failed in its constructor).

```json
{
    "DS006923": {
        "config":   {"model_name": "labram", "sfreq": 200, "window_size": 3000, "z_score": false, "model_channels": ["FP1", "..."]},
        "warnings": ["Windows at 256.0 Hz will be resampled to 200 Hz"],
        "errors":   [],
        "status":   "ok",
        "updated":  "2026-11-02T10:31:07"
    }
}
```

`verify_windows` resets the entry with `benchmark_config()` (requirements, channels, batch size, device, windows path). Later calls append; `status` becomes `"error"` on the first error.

### Warnings log

`warnings.txt` (one per model, append-only) is the full history; `benchmark-info.json` is only the latest state, read by the report.

| Piece | Behaviour |
|---|---|
| `log_warning(ds_name, message, level, details)` (classmethod) | Prints `[model] [level] message` and appends `<ISO time> [DS] [level] message` (+ `details` indented, e.g. a traceback) to `BASE_DIR/MODEL_NAME/warnings.txt`. `level="RUN"` writes a `====` separator first (the constructor logs one per run) |
| `@logs_python_warnings` | Decorator on `__init__`, `use_latent_space`, `umap`: `warnings.catch_warnings(record=True)` + `simplefilter("always")`, `ResourceWarning` ignored. Logged in `finally`, so warnings raised before an exception are kept. One line per distinct (category, message, file, line), with a count |
| `fit_umap_with_warnings` | The UMAP child process records its own warnings (they never reach the parent) and returns `(embedding, messages)`; the parent logs them. UMAP's `n_jobs value 1 overridden` (caused by `random_state`) is filtered |
| `demo.py` | Wraps each model in `try/except` and logs the failure with `level="ERROR"` and `traceback.format_exc()` |

Things that used to be silent and are now logged: skipped event UMAPs of recordings/subjects with fewer than 3 event windows, NaN/Inf embeddings, UMAP subprocess retries.

### Cache and file names

```
latent_space_collection/<DS>/
├── <MODEL>_<DS>_latent_space_windows[_with_z_score][_limit_N].pt               ← window embeddings (the cache)
├── <MODEL>_<DS>_latent_space_windows[_with_z_score][_limit_N]_subject_ids.pt   ← recording index per window
└── <MODEL>_<DS>_latent_space_{avg,median,std}_by_{recording,subject}[_with_z_score][_normalized_with_z_score][_limit_N].pt
                                                                                ← aggregated (output, not cache)
umap_plots/<DS>/
├── {avg,median,std}/<MODEL>_<DS>_<mode>_by_<group>_umap[_with_z_score][_normalized_with_z_score]_label_<column>.png
└── windows/
    ├── <MODEL>_<DS>_windows_umap[_with_z_score]_label_{<column>,event}.png
    ├── recordings_events/..._recording_<idx>_label_event.png
    └── subjects_events/..._subject_<id>_label_event.png
```

- The model runs once per dataset / z-score / limit. Normalization and aggregation are recomputed on every call.
- `_with_z_score` = input z-score; `_normalized_with_z_score` = embeddings z-score (`__suffix(mode)` adds it only for aggregated modes, so the window cache name never changes).
- Files without `_by_<group>` are from before `group_by` existed (per recording).
- The cache isn't checked against preprocessing, `SFREQ`, `WINDOW_SIZE`, `V_TO_MODEL`, `embed`, weights, or the number of recordings.

### UMAP subprocess

`umap.UMAP(min_dist=0.1, metric="cosine", random_state=42, init="random")`, `n_neighbors = min(15, N-1)` for windows, `min(5, N-1)` for groups; skipped below 3 points. Fitted in a **spawned process** (`fit_umap_with_warnings`) because numba can segfault while compiling on some machines; a crash is retried up to 5 times (deterministic thanks to `random_state`) and each retry is logged. The spawned process imports `models_bench.py` **from disk**: editing the file while a run is going changes the code the child runs. `fit_umap` (embedding only) is kept so a run started with the older code keeps working.

### Report internals

- `UMAPReport(base_dir, models).build(out_path, title)`; `full_report()` and `BenchModel.report()` are shortcuts.
- View folders (`avg`, `median`, `std`, `windows`, `windows/subjects_events`, `windows/recordings_events`) are split further by `group_by`, input z-score and embeddings normalization, parsed from file names (`UMAPReport.PLOT_NAME`; section key `(folder, group_by, z_score, norm)`).
- Each dataset section shows the first 10 warnings/errors. Overview notes skipped models, failed steps and plots with no info entry.
- 300 dpi PNGs become JPEGs 1500 px wide (1000 px for event grids, two per row), shrunk in a thread pool. `reportlab` is imported lazily.

### Adding a new model

Subclass `BenchModel`, implement `load_model` and `embed`, set the attributes:

```python
class BenchMyModel(BenchModel):
    """
    Bench MyModel. Paper Preprocessing Setup:

    - Bandpass filter: ...
    - Resample to ... Hz
    - Set unit to ...

    Font: <paper / repository link>
    """
    MODEL_NAME = "mymodel"
    SFREQ = 250
    WINDOW_SIZE = 500
    V_TO_MODEL = 1e6
    Z_SCORE = False
    REQUIRES_POSITIONS = False

    def load_model(self):
        # Return the pre-trained torch.nn.Module (download into self.CHECKPOINTS_DIR if needed)
        ...

    @classmethod
    def model_channels(cls):                 # optional
        return ["Fp1", "Fp2", ...]

    def select_channels(self, ch_names):     # optional
        return list(self.match_model_channels(ch_names))

    def embed(self, x, window_ds):
        # x: [batch, n_chans, n_times] float32 on self.device, in model units
        # self.current_picks / self.current_ch_names: channels in x
        # window_ds.ch_pos[self.current_picks]: 3D positions
        # return [batch, latent_dim]
        ...
```

Verification, logging, resampling, regrouping, units, z-score, batching, caching, aggregation, UMAP and report are inherited. Add the class to `MODELS` in [demo.py](../demo.py).

### Benchmark limitations

| # | Issue | Where |
|---|---|---|
| 1 | Cache not invalidated on model/preprocessing changes nor checked against the number of recordings | `encode_windows` |
| 2 | All windows of a recording are loaded into RAM at once (to rebuild the continuous signal) | `__prepare` |
| 3 | Unit check looks at the first window only | `verify_windows` |
| 4 | `WINDOW_SIZE = None` resamples each window alone → small edge effects | `__prepare` |
| 5 | CBraMod (`WINDOW_SIZE = None`) needs a multiple of 200 samples at 200 Hz; not checked before encoding | `BenchCBraMod` |
| 6 | Most embeddings are means over all tokens; only BENDR uses a dedicated token | `embed` methods |
| 7 | BrainOmni treats every channel as EEG and passes zero orientation | `BenchBrainomni.embed` |
| 8 | `group_by="subject"` labels points with the first recording's metadata; within-subject columns are skipped | `use_latent_space` / `umap` |
| 9 | Event label = annotation at the window centre; needs raw-based windows that keep annotations | `__window_events` |
| 10 | Few aggregated points → `n_neighbors ≤ 5` → mostly noise | `umap` |
| 11 | Subject aggregation pools windows, so longer recordings weigh more | `use_latent_space` |
| 12 | `umap(overwrite=False)` only checks the PNG exists | `umap` |
| 13 | Name-matched models (LaBraM, BENDR, BIOT, EEGPT) misread caps whose names clash with 10-20 (Biosemi); no project dataset has bipolar channels for BIOT | `match_model_channels` |
| 14 | BENDR fills missing 10-20 channels with zeros | `BenchBENDR.embed` |
| 15 | Embeddings normalization weighs every window equally: long recordings dominate the mean/std, as in aggregation | `use_latent_space` |
| 16 | The aggregated latent-space `.pt` holds only the features: which subject/recording each row is must be rebuilt (sorted subject ids, or recording order) | `use_latent_space` |
| 17 | `warnings.txt` is never truncated | `log_warning` |
