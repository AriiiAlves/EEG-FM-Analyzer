<div align="center">

# 🧠 EEG-FM-Analyzer

**How do pre-trained EEG foundation models _see_ your data?**

Clean any EEG dataset, encode it with 8 foundation models, and compare their latent spaces with UMAPs, all in one PDF.

[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MNE](https://img.shields.io/badge/MNE-1.13-1F4E79)](https://mne.tools/)
[![Braindecode](https://img.shields.io/badge/Braindecode-1.8-4B8BBE)](https://braindecode.org/)
[![Models](https://img.shields.io/badge/foundation%20models-8-8A2BE2)](#-supported-models)
[![License: MIT](https://img.shields.io/github/license/AriiiAlves/EEG-FM-Analyzer?color=green)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/AriiiAlves/EEG-FM-Analyzer)](https://github.com/AriiiAlves/EEG-FM-Analyzer/commits/main)

[Get started](#-get-started) •
[Example](#-example-sleep-and-wakefulness-ds006576) •
[Preprocessing](#-part-1--preprocessingpy) •
[UMAP benchmark](#-part-2--models_benchpy) •
[Models](#-supported-models) •
[demo.py](#-demopy) •
[Development](./Docs/DEVELOPMENT.md)

</div>

---

## ✨ Highlights

- **Any dataset in.** EEGDash (hundreds of OpenNeuro datasets), MOABB, TUH, NMT, Sleep-EDF, or any Braindecode `BaseConcatDataset`.
- **One clean pipeline.** Bad-channel detection following PREP (line noise removal + robust reference, pyprep + RANSAC), interpolation, notch, band-pass, ICA/SSP artifact removal (ICLabel when there are no EOG/ECG channels), re-reference, resampling and windowing, in parallel. Step order follows the [BESA EEG pipeline](https://brainhygienelab.wixsite.com/brain-hygiene-lab/copy-of-eeg-pipeline-1).
- **One preprocessing, every model.** Windows are adapted on the fly to each model's sampling rate, window length, units and channels.
- **8 foundation models.** BrainOmni, LaBraM, CBraMod, BENDR, BIOT, EEGPT, REVE, LUNA.
- **Latent-space views.** UMAPs per window, per recording and per subject (mean / median / std, optionally on z-scored embeddings), coloured by metadata or by event.
- **Nothing fails silently.** Every warning and error of a model (dropped channels, skipped UMAPs, NaN embeddings, library warnings, crashes) goes to `Model-Benchmarks/<model>/warnings.txt`.
- **Resumable.** Stop at any time; finished recordings, embeddings and plots are skipped on the next run.
- **One PDF.** Every plot, status and warning organised by model → dataset → view.

---

## 🔬 Example: sleep and wakefulness (ds006576)

[ds006576](https://openneuro.org/datasets/ds006576) (OpenNeuro, loaded through EEGDash) has one 64-channel EEG session per participant, 62–154 min long, in one of three conditions (the `group` column): a **REM** nap, an **NREM** nap or quiet **WAKE**. This is exactly what [`demo.py`](#-demopy) runs: of the 67 recordings, 55 are kept (10 dropped for more than 20 % bad channels, 2 with a missing data file on the server).

**1. Preprocessing**: PSD of recording 10 (subject 115, NREM) before and after cleaning. *Before*: the bad channels found by pyprep are the grey dashed lines. *After*: bad channels interpolated, 60 Hz notch, 0.1–100 Hz band-pass, average reference, resampled to 256 Hz. The alpha peak (~10 Hz) survives the cleaning.

<p align="center">
  <b>Before</b><br>
  <img src="Examples/PreProcessed-Datasets/DS006576/Recordings-PSDs/before/psd_recording_10_before.png" alt="PSD of a ds006576 recording before cleaning, with the bad channels dashed" width="80%">
</p>

<p align="center">
  <b>After</b><br>
  <img src="Examples/PreProcessed-Datasets/DS006576/Recordings-PSDs/after/psd_recording_10_after.png" alt="PSD of the same recording after cleaning" width="80%">
</p>

**2. Benchmark, one dot per subject**: LaBraM embeddings, z-scored per latent dimension over all windows, then averaged per subject. Without any fine-tuning, the **WAKE** subjects fall in a cluster of their own (with 6 NREM subjects), while **REM** and **NREM** mix on the other side.

<p align="center">
  <img src="Examples/Model-Benchmarks/labram/umap_plots/DS006576/avg/labram_DS006576_avg_by_subject_umap_normalized_with_z_score_label_group.png" alt="LaBraM UMAP of ds006576, one dot per subject, coloured by REM / NREM / WAKE" width="70%">
</p>

**3. Benchmark, one dot per window**: REVE, one dot per 10 s window. Windows of the same recording form strands: REVE mostly recognises the recording. Wake windows still gather at the bottom.

<p align="center">
  <img src="Examples/Model-Benchmarks/reve/umap_plots/DS006576/windows/reve_DS006576_windows_umap_with_z_score_label_group.png" alt="REVE UMAP of ds006576 windows, coloured by REM / NREM / WAKE" width="70%">
</p>

How often the nearest neighbours (cosine distance on the embeddings, before UMAP) share a label, for every model:

| Model | Subjects: same `group`, 5 nearest | Windows: same recording, 10 nearest | Windows: same `group`, 10 nearest from **other** recordings |
|---|---|---|---|
| LaBraM | **0.65** | 0.50 | 0.47 |
| LUNA | 0.60 | 0.13 | 0.45 |
| BrainOmni | 0.59 | 0.09 | 0.46 |
| CBraMod | 0.59 | 0.08 | 0.43 |
| EEGPT | 0.56 | 0.66 | 0.50 |
| REVE | 0.55 | **0.84** | **0.53** |
| BENDR | 0.35 | 0.02 | 0.33 |
| BIOT | — | — | — (needs bipolar channels) |
| *chance* | *0.33* | *0.02* | *0.33* |

Every model except BENDR places subjects of the same condition closer than chance, and REVE, EEGPT and LaBraM strongly cluster the windows of each recording. Treat it as a hint, not a result: the conditions also differ in length (WAKE 86 min on average, NREM 100, REM 121), and every subject has a single recording, so subject and condition can't be fully separated.

📁 **[`Examples/`](./Examples/)** holds what both tools generated for this dataset (without the windows and embeddings): the PSDs of recording 10 before/after cleaning, the UMAPs of every model per window and per subject (coloured by `group`, `subject`, `sex`, `task`) and the `params.json` / `benchmark-info.json` files.

---

## 🚀 Get started

### Install

Needs **Python 3.12** (other versions are not tested) and 2 GB (CPU) to 7 GB (GPU) of disk for the environment.

**1. Clone and create a virtual environment**

```bash
git clone https://github.com/AriiiAlves/EEG-FM-Analyzer.git
cd EEG-FM-Analyzer
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

No Python 3.12 on your system? Use [uv](https://docs.astral.sh/uv/), which downloads it for you: `uv venv --python 3.12 .venv`, activate it, then replace `pip install` with `uv pip install` below.

**2. Install PyTorch for your machine** (skip this step on Linux with a recent NVIDIA driver)

| Your machine | Command |
|---|---|
| Linux + NVIDIA driver ≥ 580 (`nvidia-smi`) | nothing: step 3 installs torch with CUDA 13 |
| Linux / Windows + older NVIDIA driver, or Windows + any NVIDIA GPU | `pip install torch==2.14.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126` |
| No NVIDIA GPU (Linux / Windows) | `pip install torch==2.14.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu` |
| macOS (Apple Silicon, macOS ≥ 14) | nothing: runs on CPU |

The CPU build is ~1.5 GB instead of ~6 GB. Everything works on CPU; only encoding is slower.

**3. Install the rest and check**

```bash
pip install -r requirements.txt
python -c "import preprocessing, models_bench, torch; print('OK - CUDA:', torch.cuda.is_available())"
```

> Model weights download from Hugging Face on first use. Always run from the repository root: outputs are created relative to the current directory.

<details>
<summary><b>Installation problems?</b></summary>

| Symptom | Fix |
|---|---|
| `python3.12: command not found` | Install Python 3.12 ([python.org](https://www.python.org/downloads/), `pyenv`, or the deadsnakes PPA on Ubuntu), or use `uv` as above |
| `ensurepip is not available` when creating `.venv` (Debian / Ubuntu) | `sudo apt install python3.12-venv`, delete `.venv` and create it again |
| `ModuleNotFoundError` although you installed everything | The environment is not active: `source .venv/bin/activate`. `which python` must point inside `.venv/` |
| `torch.cuda.is_available()` is `False` on an NVIDIA machine | The driver is too old for CUDA 13. `pip uninstall -y torch torchaudio`, then the `cu126` command of step 2 |
| Errors after updating the repository, or an old `.venv` | Delete `.venv` and redo steps 1–3: older versions of `requirements.txt` pinned Linux-only CUDA packages and `deepspeed` |

</details>

### Two independent tools

| | [`preprocessing.py`](#-part-1--preprocessingpy) | [`models_bench.py`](#-part-2--models_benchpy) |
|---|---|---|
| **Does** | Loads a raw EEG dataset, cleans each recording, cuts it into windows | Encodes windows with a foundation model, plots UMAPs, builds PDF reports |
| **Main class** | `DatasetManager` | `BenchBrainomni`, `BenchLabram`, … (`Bench*`) and `UMAPReport` |
| **Input** | A dataset (EEGDash, MOABB, local, …) | A folder of saved windows (any Braindecode windows) |
| **Output** | `PreProcessed-Datasets/<DS>/` | `Model-Benchmarks/<model>/`, `Reports/` |
| **Needs a GPU** | no | recommended |

They only meet on disk: `models_bench.py` reads the windows that `preprocessing.py` saves. Use either one alone, or chain them with [`demo.py`](#-demopy):

```mermaid
flowchart LR
    A[(EEG dataset)] --> B["preprocessing.py<br/><code>DatasetManager</code>"]
    B --> C[/"PreProcessed-Datasets/&lt;DS&gt;/<br/>clean windows (Volts)"/]
    C --> D["models_bench.py<br/><code>Bench*</code>"]
    D --> E[/UMAP plots/]
    E --> F["models_bench.py<br/><code>UMAPReport</code>"]
    F --> G[/PDF report/]
```

---

# 🧹 Part 1 · `preprocessing.py`

Turns a raw EEG dataset into clean, fixed-length windows saved to disk. Each **recording** (one subject / session / run) is processed independently, several at a time.

## Example

```python
import mne
from preprocessing import DatasetManager

# Optional: make the channel names match a standard montage (see "Channel names and montages")
def my_channels(raw: mne.io.Raw) -> mne.io.Raw:
    raw.rename_channels({ch: ch.split('_')[-1] for ch in raw.ch_names})   # "EEG_Fp1" -> "Fp1"
    return raw

dm = DatasetManager(data_dir="./data")                  # one manager per dataset; raw downloads go to data_dir
dm.load_eegdash_dataset("ds006576")                     # or load_moabb_dataset("BNCI2014_001"), ...
# dm.inspect_dataset()                                  # optional: full text report of the raw data

dm.preprocess_and_window(
    output_dir="DS006576",            # -> PreProcessed-Datasets/DS006576/
    channels_treatment=my_channels,   # None = keep channels as they are
    montage="colin27_1020",           # electrode positions ("" = auto-detect, "keep" = from file)
    value_multiplier=1.0,             # data already in Volts (1e-6 if the file is in µV)

    # cleaning
    l_freq=0.1, h_freq=75,            # band-pass (Hz)
    notch_freqs=[50, 60],             # mains noise
    bad_ch_tolerance=0.2,             # drop the recording if > 20% of channels are bad
    ransac=True,                      # better bad-channel detection (slower)
    treat_artifacts=True, ica=True,   # remove artifacts with ICA (EOG/ECG channels or ICLabel)

    # output format
    ref_channels=[],                  # average reference
    down_freq=256,                    # resample to 256 Hz
    window_size=512,                  # 512 samples = 2 s windows

    # execution
    n_jobs=4,                         # 4 recordings in parallel
    overwrite=False,                  # skip recordings already done
)
```

Already-cleaned dataset? Keep only the formatting steps:

```python
dm.load_eegdash_dataset("ds006923", file_filter="acq-epochs")
dm.preprocess_and_window("DS006923", montage="keep", skip_cleaning=True, down_freq=256, window_size=512)
```

## Loading data

| Loader | Source | Download |
|---|---|---|
| `load_eegdash_dataset(id, subject_limit=0, file_filter=None)` | [EEGDash](https://eegdash.org/) (OpenNeuro/NEMAR, `ds00xxxx`) | automatic |
| `load_moabb_dataset(name, subject_limit=0)` | [MOABB](https://moabb.neurotechx.com/) (BCI benchmarks) | automatic |
| `load_sleep_physionet_dataset(subject_limit=0, crop_wake_mins=30)` | Sleep-EDF | automatic |
| `load_tuh_dataset(path, abnormal=True, subject_limit=0)` | TUH / TUH Abnormal | manual (local path) |
| `load_nmt_dataset(path, subject_limit=0)` | NMT | manual (local path) |
| `load_generic_dataset(dataset, subject_limit=0, name="generic")` | any Braindecode `BaseConcatDataset` (`name` names the `inspect_dataset()` report) | — |

- `subject_limit=N` keeps the first **N recordings** (not subjects). `0` = all. Handy for a quick test run. For N real subjects (all their recordings), filter after loading:

  ```python
  from braindecode.datasets import BaseConcatDataset
  subjects = sorted({rec.description["subject"] for rec in dm.dataset.datasets})[:10]
  dm.dataset = BaseConcatDataset([rec for rec in dm.dataset.datasets if rec.description["subject"] in subjects])
  ```

  Recordings are tracked by position, so a filtered dataset needs its own `output_dir` (see [Tips](#tips)).
- Raw files are downloaded to `DatasetManager(data_dir=...)` (default `./data`). Big datasets: point it to a disk with room, e.g. `data_dir="D:/data"`. Only the recordings you keep are downloaded, when they are processed.
- `file_filter="acq-epochs"` keeps only files whose BIDS path contains that text (the others are never downloaded).
- Find datasets with `get_eegdash_datasets(dataset=..., task=..., limit=50)` and `get_moabb_datasets()`.
- `inspect_dataset()` writes a full report (channels, rates, events, per-channel stats) to a `.txt` file (slow on big datasets). `inspect_recording(raw)` prints a short summary of one recording.

## How it works

```
 STAGE 1 (cheap)                                  STAGE 2 (expensive)
 ─────────────────────────────────                ─────────────────────────────────────
 1. channels_treatment  rename / drop             7. interpolate bads (spherical spline)
 2. montage             3D positions              8. notch            50 / 60 Hz
 3. verify positions    every channel placed      9. band-pass        l_freq – h_freq
 4. × value_multiplier  convert to Volts         10. ICA or SSP       EOG/ECG or ICLabel
 5. detect bad channels PREP on a copy:          11. keep EEG only
                        line noise ▸ robust ref ▸ pyprep (+ RANSAC)
 6. PSD "before"        bad channels marked     12. re-reference     average or custom
                │                                13. resample         down_freq
                ▼                                14. PSD "after"
     too many bads? ──► drop recording           ──► fixed-length windows ──► disk
```

| Choice | Reason |
|---|---|
| **Two stages** | Checking `bad_ch_tolerance` before ICA/filtering drops unusable recordings before the expensive work. |
| **Bad channels the PREP way (step 5)** | The [PREP pipeline](https://doi.org/10.3389/fninf.2015.00016) (Bigdely-Shamlo et al. 2015) detects bad channels only after removing line noise and referencing to a **robust average** (estimated iteratively without the bad channels): detected against the original reference, a noisy reference makes every channel look bad, or hides real bad ones. Step 5 runs `pyprep.PrepPipeline` (line noise at `notch_freqs` and their harmonics, then robust reference) on a **copy** and keeps only the bad-channel list; the signal goes on unchanged to steps 7–12. No high-pass is needed first: `NoisyChannels` removes trends below 1 Hz itself. Slower than a single detection: several detection rounds, each with RANSAC if `ransac=True`. |
| **Per recording, not per subject** | A subject can have many runs (BNCI2014_001 has 12). One bad run drops only that run. |
| **Units first (step 4)** | MNE and the models expect **Volts**. Converting early means every later step sees the same unit. |
| **BESA order: bad channels → filters → ICA** | Steps 7–10 follow the [BESA EEG pipeline](https://brainhygienelab.wixsite.com/brain-hygiene-lab/copy-of-eeg-pipeline-1). ICA works better on filtered data without broken channels. Interpolated channels stay marked as bad (so the "after" PSD shows them) but are cleaned by ICA/SSP and re-referenced like the others. They add no information, so the number of ICA components is the numerical rank of the data (good channels, minus one with average reference). |
| **Re-reference after ICA** | BESA re-references first. Here it comes after interpolation and ICA, so bad channels and artifacts don't spread into every channel through the reference, and a custom reference (whose channels are removed) is applied to clean data. |
| **EEG-only after ICA (step 11)** | ICA/SSP needs the EOG/ECG channels to find the artifacts; they are dropped right after. |
| **Notch at 50 _and_ 60 Hz** | Each notch removes well under 1 Hz. Using the **same** notch on every dataset stops models from separating datasets by their mains frequency. |

### Epoched vs. continuous data

- **Continuous data** is one uninterrupted recording (channels × samples), with events marked at their real time.
- **Epoched data** is a set of separate segments already cut around events (epochs × channels × samples). The time between epochs is gone.

The conversion is done by **EEGDash, not by this code**, when it loads an epoched EEGLAB `.set` (`_load_raw_from_eeglab_epochs` in `eegdash/dataset/io.py`):

1. Reads the epochs with `mne.io.read_epochs_eeglab` (or a manual fallback reader, tagged `[manual fallback]` in the description).
2. Joins them end to end: epoch `i` fills samples `[i·n_times, (i+1)·n_times)` → (channels × epochs·samples).
3. Wraps the result in a regular `mne.io.RawArray`.
4. Rebuilds the events as zero-duration annotations at each epoch start (+ `tmin`), since the original positions pointed to a recording that no longer exists.
5. Writes `"Converted from N epochs (X s each)"` in `raw.info["description"]`.

The result **looks** continuous but has artificial joins between epochs. `preprocessing.py` detects it from that description, emits an `EpochedRecordingWarning`, crops each epoch to whole windows (no window mixes two epochs) and gives every window its epoch's label (e.g. ds006923, 4 × 50 s). Filters still run across the joins, so expect small edge effects near them.

## Parameters of `preprocess_and_window`

### Output and channels

| Parameter | Default | What it does | How to choose |
|---|---|---|---|
| `output_dir` | — | Folder inside `PreProcessed-Datasets/` | One per dataset **and** per set of settings. Changing settings? Use a new name |
| `channels_treatment` | `None` | Function `raw → raw` applied first to every recording | Needed when names don't match a montage, EOG/ECG aren't typed, or there are non-scalp channels. See [below](#channel-names-and-montages) |
| `montage` | `""` | Gives each channel a 3D position (needed for interpolation, topomaps and several models) | Pass an MNE name, e.g. `"colin27_1020"` for 10-20 names ([./Docs/MONTAGES.md](./Docs/MONTAGES.md)). `"keep"` if the file or your `channels_treatment` already sets positions. `""` auto-detects, but **asks you** if several montages fit: avoid it in unattended runs |
| `value_multiplier` | `1.0` | Multiplies the data to get **Volts** | `1.0` if the file is in V (most EEGDash/MOABB). `1e-6` if in µV. Wrong units make the models see noise; the benchmark warns if windows don't look like Volts |

### Cleaning

| Parameter | Default | What it does | How to choose |
|---|---|---|---|
| `l_freq` | `1` | High-pass cutoff (Hz) | `0.1` keeps slow activity (what most models used). `1` gives cleaner ICA but removes delta below 1 Hz |
| `h_freq` | `40` | Low-pass cutoff (Hz) | `75` keeps gamma (LaBraM, LUNA). Keep it below `down_freq / 2` |
| `notch_freqs` | `[]` | Mains frequencies removed | `[50, 60]` to treat every dataset the same; `[50]` or `[60]` for one region; `[]` if already removed |
| `bad_ch_tolerance` | `0.15` | Max fraction of bad EEG channels before the recording is **dropped** | `0.15`–`0.2` is typical. Raise it to keep more recordings (more interpolated channels) |
| `ransac` | `True` | Adds RANSAC to pyprep's bad-channel detection | `True` is more accurate but much slower (it runs in every PREP detection round). `False` for quick tests or huge datasets |
| `treat_artifacts` | `True` | Removes artifacts | With channels **typed** `eog`/`ecg`: components correlated with them. Without them: ICLabel (mne-icalabel) on average-referenced data, ICA fitted on a 1–100 Hz copy with extended Infomax; components not labeled `brain`/`other` are removed |
| `ica` | `True` | Artifact method: ICA (components = data rank) or SSP | `True` (ICA) is better; `False` (SSP) is faster but needs EOG/ECG channels (skipped without them) |
| `skip_cleaning` | `False` | Skips bad-channel detection, artifacts, notch and band-pass | `True` for datasets that are **already cleaned**: the 6 cleaning parameters above are then ignored |

### Format

| Parameter | Default | What it does | How to choose |
|---|---|---|---|
| `ref_channels` | `[]` | Re-reference | `[]` = average reference (what most models expect). A list (e.g. `["M1", "M2"]`) uses those channels, which are then **removed** |
| `down_freq` | `200` | Final sampling rate (Hz) | **256** to feed every model: `models_bench.py` downsamples per model, but can't recover a lower rate |
| `window_size` | `512` | Samples per window (no overlap; last partial window dropped) | Seconds = `window_size / down_freq`. 512 @ 256 Hz = 2 s. It doesn't need to match the models: they regroup windows. Smaller windows = more UMAP points |

### Execution

| Parameter | Default | What it does | How to choose |
|---|---|---|---|
| `n_jobs` | `4` | Recordings processed at the same time | RAM grows with it (each worker holds a full recording running ICA). Start at 4. `1` = sequential, easiest to debug |
| `overwrite` | `False` | Redo recordings already saved or dropped | `False` to resume an interrupted run. `True` to redo everything |

## Channel names and montages

Every EEG channel needs a 3D position, and its name must match the montage **exactly** (case-sensitive; [./Docs/MONTAGES.md](./Docs/MONTAGES.md) lists every MNE montage and its names). Fix mismatches in a `channels_treatment`, defined at **module level** (it is sent to parallel workers, so no lambdas):

```python
def my_channels(raw):
    raw.rename_channels({ch: ch.split('_')[-1] for ch in raw.ch_names})             # "EEG_Fp1" -> "Fp1"
    raw.set_channel_types({'LOC': 'eog', 'EKG': 'ecg'}, on_unit_change='ignore')    # enables artifact removal
    raw.drop_channels(['Status'], on_missing='ignore')                               # no scalp position
    return raw                                                                       # must return raw
```

> Use `colin27_*` names: MNE 1.14 removes the old `standard_*` ones.

## Outputs

```
PreProcessed-Datasets/<output_dir>/
├── params.json                 settings used + dropped recordings and why
├── PreProcessed-EEG/<idx>/     clean windows of recording <idx> (gaps = dropped recordings)
└── Recordings-PSDs/            PSD + topomap per recording, before/ and after/ cleaning
```

Check `Recordings-PSDs/after/` to judge the cleaning (e.g. the notch removed the line noise). Reload the windows anywhere with Braindecode:

```python
from braindecode.datautil import load_concat_dataset
windows = load_concat_dataset("PreProcessed-Datasets/DS006576/PreProcessed-EEG", preload=False)
```

## Resuming

| Situation | `overwrite=False` | `overwrite=True` |
|---|---|---|
| Recording already saved | skipped | redone |
| Recording in `params.json["dropped"]` | skipped | retried |
| Settings differ from `params.json` | you are **asked**: keep the saved settings, or reprocess everything with the new ones | same |

A recording is dropped when it has **too many bad channels** or **any error** occurs; the reason is saved in `params.json`. To retry one, delete its entry from `dropped`.

## Tips

- **Pass `montage=` for unattended runs** (`nohup`, cluster): auto-detection and the "settings changed" prompt wait for keyboard input.
- **One `DatasetManager` per dataset.** It remembers the montage between calls.
- **Don't reorder the dataset** (new version, different `file_filter`) in an existing `output_dir`: recordings are tracked by position.
- **Slow start** on network drives: importing MNE/braindecode can take minutes, and each worker re-imports.
- **EEGDash looks for `.dat` files** next to every BrainVision `.vhdr` (`.eeg`, `.vmrk` and `.dat`) and logs `Companion file .dat not found` when the dataset stores its data in `.eeg` (the usual case). The warning is harmless; to skip the lookup, see the top of [demo.py](demo.py).
- **Not every file of an OpenNeuro dataset is EEG.** EEGDash only indexes the EEG recordings: ds006576 is ~700 GB on OpenNeuro (fMRI + EEG) but only ~52 GB are downloaded.

---

# 📊 Part 2 · `models_bench.py`

Encodes saved windows with a pre-trained foundation model, aggregates the embeddings, and plots UMAPs of the latent space. Works on any folder of Braindecode windows (in Volts), not only those made by `preprocessing.py`.

## Example

```python
from models_bench import BenchLabram

bench = BenchLabram(
    "PreProcessed-Datasets/DS006576/PreProcessed-EEG",       # windows folder
    "DS006576",                                              # name used in outputs
    batch_size=16,                                           # lower it if the GPU runs out of memory
)                                                            # checks the windows, then loads the model

bench.use_latent_space("windows")                  # encode (once, cached): one dot per window
bench.umap()                                       # one PNG per metadata column + event UMAP

for group_by in ["recording", "subject"]:
    for mode in ["avg", "median", "std"]:
        bench.use_latent_space(mode, group_by=group_by)   # reuses the cached embeddings, z-scores them, aggregates
        bench.umap()

bench.use_latent_space("avg", group_by="subject", norm_embeddings=False)   # same, without the embeddings z-score
bench.umap()

BenchLabram.report()                               # -> Reports/UMAP-Report-labram.pdf
```

Swap `BenchLabram` for any [supported model](#-supported-models); the calls are the same.

## How it works

```
windows on disk ─► verify ─► load model ─► adapt ─► embed ─► cache ─► z-score embeddings ─► aggregate ─► UMAP ─► PNG
                                                                       (avg / median / std only, optional)
```

**1. Verify before loading.** The constructor checks channels, positions, length and units **before** downloading the model. An incompatible dataset fails fast, with a report saved in `benchmark-info.json`.

**2. Adapt the windows.** Every model declares what it needs (rate, window length, units, channels). The windows of a recording are joined back into one signal, resampled **once**, and split into the model's window length:

```
preprocessed:  |── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|   256 Hz
                                         join ▸ resample ▸ split
LaBraM (15 s): |────────────────────────── 15 s @ 200 Hz ───────────────────────...  leftover dropped
BrainOmni(2 s):|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|── 2 s ──|   256 Hz
```

Then `× V_TO_MODEL` (Volts → model units) → optional per-channel z-score → `embed()` → one vector per window.

**3. Encode once.** Window embeddings are cached on disk. Every mode and `group_by` reuses them; only the first call runs the model.

**4. Normalize the embeddings** (`norm_embeddings=True`, the default; `avg` / `median` / `std` only). Once the embeddings of **every window of every recording** are ready, each latent dimension is z-scored over all of them (mean 0, std 1). Without it, a few dimensions with a large scale dominate the mean and the distances UMAP sees. The cached embeddings stay raw, so turning it on or off never re-runs the model. Constant dimensions are set to 0 and reported in `warnings.txt`.

```
window embeddings [N_windows, latent_dim]  ─►  (x − mean) / std  per latent dimension  ─►  aggregate  ─►  UMAP
```

Not to be confused with `z_score`, which normalizes the **input signal** (per channel, per window) before the model.

### How aggregation works

Aggregation happens **before** UMAP: UMAP only ever sees one vector per group. Example with `group_by="subject"`, `latent_dim = 1000`, and sub-01 having two recordings:

```
Recording A (sub-01): 300 windows ─► [300, 1000] ┐
                                                 ├─ stack ─► [400, 1000] ─ mean over windows ─► [1000]   ← sub-01's single dot
Recording B (sub-01): 100 windows ─► [100, 1000] ┘

sub-01 ─► [1000]
sub-02 ─► [1000]
 ...
sub-50 ─► [1000]
           ↓
UMAP input: [50, 1000] ─► 50 dots in the plot
```

- Only the **windows axis** collapses; `latent_dim` is kept.
- Windows are **pooled, then aggregated once**: every window weighs the same, not every recording. Above, sub-01 = `0.75 · mean_A + 0.25 · mean_B`. Longer recordings pull the subject toward themselves.
- `median` and `std` are taken per feature over the pooled windows. A subject's `std` also includes the shift **between** its recordings.
- `group_by="recording"` does the same with one group per recording. `mode="windows"` skips aggregation: sub-01 would be 400 dots.

### The views

| `mode` | One dot per | Coloured by |
|---|---|---|
| `"windows"` | window | every metadata column + **event** under the window centre |
| `"windows-detailed"` | window | same, plus one event UMAP **per recording** and **per subject** |
| `"avg"` / `"median"` / `"std"` | recording or subject (`group_by`) | every metadata column |

- `age` columns → continuous colormap; `subject` → each dot labelled; anything else → categorical legend.
- Event UMAPs drop windows outside every annotation and share one event → colour mapping. Resting-state data without annotations gets no event plots.
- UMAP: `metric="cosine"`, `min_dist=0.1`, `random_state=42`, `n_neighbors` 15 (windows) or 5 (groups).

## 🤖 Supported models

| Class | Rate | Window | Units | Z-score | Channels | Weights |
|---|---|---|---|---|---|---|
| `BenchBrainomni` | 256 Hz | 2 s | µV | ✅ | any · needs 3D positions | `OpenTSLab/BrainOmni` |
| `BenchLabram` | 200 Hz | 15 s | µV | — | 10-20 names known by LaBraM | `braindecode/labram-pretrained` |
| `BenchCBraMod` | 200 Hz | as preprocessed | 100 µV | — | any | `braindecode/cbramod-pretrained` |
| `BenchBENDR` | 256 Hz | 4 s | µV | — | 19 × 10-20 (missing → zeros) | `braindecode/braindecode-bendr` |
| `BenchBIOT` | 200 Hz | 10 s | µV | — | 18 **bipolar** (`FP1-F7`, …) | `braindecode/biot-pretrained-six-datasets-18chs` |
| `BenchEEGPT` | 256 Hz | 4 s | mV | — | any subset of its 62 × 10-20 | `braindecode/eegpt-pretrained` |
| `BenchREVE` | 200 Hz | 10 s | V | ✅ | any · needs 3D positions | `brain-bzh/reve-base` ⚠️ own licence |
| `BenchLUNA` | 256 Hz | 5 s | µV | ✅ | any · needs 3D positions | `PulpBio/LUNA` ⚠️ CC BY-ND 4.0 |

```python
BenchEEGPT.expected_channels()   # list the channel names a model accepts (no data, no weights)
```

<details>
<summary><b>Model notes</b> (paper preprocessing and how each embedding is taken)</summary>

| Model | Paper preprocessing | Embedding |
|---|---|---|
| **BrainOmni** | 0.1–96 Hz, 50/60 Hz notch, 256 Hz, avg. ref, per-channel z-score | `encode()` with 3D positions, mean over tokens. 2 s avoids zero-padding (longer: `512 + k·384`) |
| **LaBraM** | 0.1–75 Hz, 50 Hz notch, 200 Hz, µV | Features, mean over tokens. Accepts **exactly** 15 s, so far fewer windows than other models; one window can span several events |
| **CBraMod** | 0.3–75 Hz, 60 Hz notch, 200 Hz, 30 s windows, 100 µV | Features, mean over tokens. Window must be a multiple of 200 samples |
| **BENDR** | 256 Hz, 19 × 10-20 + scale channel, min-max to [-1, 1] | Contextualizer start token. Missing channels are zeros (as in DN3 pre-training) |
| **BIOT** | 200 Hz, 10 s, TUH double banana, 95th-percentile scaling | Each channel gets its BIOT position embedding, mean over tokens |
| **EEGPT** | 256 Hz, 4 s, mV, avg. ref, 62 × 10-20 | 4 summary tokens × 512, mean over time → 2048 values |
| **REVE** | 0.5–99.5 Hz, 200 Hz, z-score clipped at ±15σ | Features (4D positional encoding), mean over channels and patches |
| **LUNA** | 0.1–75 Hz, 50/60 Hz notch, 256 Hz, 5 s, per-channel z-score | Temporal-encoder latent, mean over patches |

</details>

Want another model? See [Adding a new model](./Docs/DEVELOPMENT.md#adding-a-new-model).

## API

### `Bench*(windows_path, ds_name, batch_size=16)`

| Parameter | What it does |
|---|---|
| `windows_path` | Folder with the saved windows (`PreProcessed-Datasets/<DS>/PreProcessed-EEG`) |
| `ds_name` | Dataset name used in output folders and file names |
| `batch_size` | Windows encoded at once. Lower it if the GPU runs out of memory |

Runs on CUDA when available, otherwise CPU.

### `use_latent_space(mode="avg", limit=0, z_score=None, group_by="recording", norm_embeddings=True)`

| Parameter | What it does |
|---|---|
| `mode` | `"windows"`, `"windows-detailed"`, `"avg"`, `"median"` or `"std"` (see [views](#the-views)) |
| `group_by` | `"recording"` or `"subject"`. Ignored for the windows modes |
| `z_score` | Z-score of the **input windows** (per channel). `None` = model default; `True` / `False` forces it |
| `norm_embeddings` | Z-score of the **output embeddings** (per latent dimension, over every window) before aggregating. Adds `_normalized_with_z_score` to the latent space and plot names. Ignored for the windows modes |
| `limit` | Encode only the first N recordings (`0` = all). Good for a quick test; cached separately |

### Other methods

| Method | What it does |
|---|---|
| `umap(overwrite=False)` | Fits UMAP and saves one PNG per label. Existing plots are skipped unless `overwrite=True` |
| `encode_windows(limit=0)` | Raw window embeddings `[N_windows, latent_dim]` + the recording index of each |
| `expected_channels()` | Prints the channel names the model accepts |
| `report(out_dir=None)` | PDF for this model only |
| `log_warning(ds_name, message, level="WARNING", details="")` | Classmethod: prints the message and appends it to `warnings.txt` (`details`, e.g. a traceback, goes only to the file) |

## Warnings log

Each model keeps a `Model-Benchmarks/<model>/warnings.txt` with **everything that may have gone wrong**, run after run (each run starts with a `====` line):

```
====================================================================================================
2026-12-17T14:08:46 [DS006576] [RUN] New run (windows: ./PreProcessed-Datasets/DS006576/PreProcessed-EEG)
2026-12-17T14:08:46 [DS006576] [WARNING] Model channels missing in the recording (2/19): ['T5', 'T6']
2026-12-17T14:09:11 [DS006576] [PYTHON-WARNING] [umap] UserWarning: ... (file.py:123) (x40)
2026-12-17T14:09:15 [DS006576] [ERROR] Model skipped: ValueError: ...
    Traceback (most recent call last): ...
```

| Level | Logged when |
|---|---|
| `WARNING` | Channels dropped or missing, windows resampled or regrouped, data not in Volts, UMAP skipped (fewer than 3 points, no events, recording or subject with too few event windows), UMAP subprocess crashed and retried |
| `ERROR` | `verify_windows` errors, embeddings with NaN/Inf before the UMAP (with their recordings), a model that failed (with `log_warning`, as in `demo.py`) |
| `PYTHON-WARNING` | `warnings.warn` of any library (MNE, UMAP, seaborn, torch, …) during the constructor, `use_latent_space` and `umap`, including the UMAP subprocess. Repeated ones are counted (`x40`). `ResourceWarning` and UMAP's expected `n_jobs ... overridden` are ignored |

`benchmark-info.json` keeps the latest status per dataset (for the PDF); `warnings.txt` keeps the full history.

## Reports

`UMAPReport` reads the plots already on disk (no model, no GPU) and builds a PDF:

```python
from models_bench import full_report, BenchLabram, UMAPReport

full_report()                    # every model in Model-Benchmarks/  -> Reports/UMAP-Report.pdf
BenchLabram.report()             # one model                          -> Reports/UMAP-Report-labram.pdf
UMAPReport("Model-Benchmarks", models=["cbramod", "brainomni_base"]).build(
    "Reports/CBraMod-vs-BrainOmni.pdf", title="CBraMod vs BrainOmni")   # any selection, in that order
```

- Cover, **overview table** (plots and status per model × dataset, skipped models, failed steps), table of contents.
- Sections **model → dataset → view**, each dataset starting with its warnings and errors; the same hierarchy as PDF bookmarks. Views are split by `group_by`, input z-score and embeddings normalization.
- Images are embedded as reduced JPEGs. The full 8 models × 5 datasets report is ~220 MB (mostly `windows-detailed` grids).

## Outputs

```
Model-Benchmarks/<model>/
├── benchmark-info.json         config, warnings, errors and status per dataset (latest run)
├── warnings.txt                every warning and error, all runs
├── latent_space_collection/    cached embeddings (.pt); aggregated ones end in _normalized_with_z_score if normalized
└── umap_plots/<DS>/
    ├── avg/ median/ std/       one PNG per label, by recording and by subject (± _normalized_with_z_score)
    └── windows/                per-window PNGs + event UMAPs
        ├── recordings_events/  (windows-detailed)
        └── subjects_events/    (windows-detailed)

Reports/                        PDF reports
```

## Tips

- **Check `warnings.txt`** after a run: a plot can be saved even when some channels were dropped or some windows had NaN embeddings.
- **No GPU used?** `torch.cuda.is_available()` must be `True`; a `+cpu` torch build (see [Install](#install)) encodes a few windows per second, i.e. hours per model on a large dataset.
- **Stale cache.** The embedding cache only knows dataset, z-score and limit. After re-preprocessing or changing a model, delete `Model-Benchmarks/<model>/latent_space_collection/<DS>/` and call `umap(overwrite=True)`.
- **Units.** Windows must be in Volts; a warning appears if they don't look like it.
- **Name-based models** (LaBraM, BENDR, BIOT, EEGPT) only see 10-20 names. Rename caps whose names clash (e.g. Biosemi `A1…D32`, where Biosemi `C3` is frontal): in a `channels_treatment`, set the `biosemi128` montage, give the 10-20 name to the channels that have one, prefix the others (e.g. `BS-A2`) and preprocess with `montage="keep"`. BIOT needs bipolar channels; with unipolar data it fails verification.
- **BENDR with few channels** sees mostly zeros.
- **Few dots = noisy UMAP.** With ~10 subjects, aggregated plots mostly reflect noise.
- **Event labels** come from the annotation at the window **centre**. Long windows (LaBraM's 15 s) can span several events.

---

# 🎬 `demo.py`

A short, end-to-end run of both tools on one dataset: **ds006576** (REM / NREM nap and quiet wake, see the [example](#-example-sleep-and-wakefulness-ds006576)). Run it from the repository root: `python demo.py`.

1. **Load** ds006576 from EEGDash; raw files go to `DATA_DIR`.
2. **Channels**: `fix_channels` renames `EEG_Fp1` → `Fp1` so the names match the `colin27_1020` montage.
3. **Preprocess**: 0.1–100 Hz band-pass, 60 Hz notch (US recordings), bad-channel tolerance 0.2, 256 Hz, 2 s windows, 2 recordings in parallel.
4. **Benchmark**: for every model in `MODELS`, `use_latent_space("avg", group_by="subject", norm_embeddings=True)` and `umap()`. Swap the call for `use_latent_space("windows")` to get one dot per window (both are already in the file, one commented out).

| Setting | Controls |
|---|---|
| `DATASET`, `OUTPUT_DIR` | EEGDash id and output folder (`DS006576`) |
| `DATA_DIR` | Where the raw files are downloaded (`D:/data`: ~52 GB) |
| `MODELS` | The `Bench*` classes to compare (delete one to skip it) |
| `SUBJECT_LIMIT` | Used by the commented-out subject filter, for a quick test run |

- **Resumable**: recordings, embeddings and plots already on disk are skipped (`overwrite=False`).
- **Failures don't stop the loop**: a model that fails (BIOT, which needs bipolar channels) is logged with its traceback in `Model-Benchmarks/<model>/warnings.txt` and the next model runs.
- **BrainVision `.dat` lookup** is turned off at the top of the file (ds006576 stores its data in `.eeg`), so EEGDash doesn't search for files that don't exist.
- **PDF**: the demo doesn't build it; afterwards run `python -c "from models_bench import full_report; full_report()"`.
- **Long runs over SSH**: keep a log (`python demo.py 2>&1 | tee demo.log`); a dropped connection can take the terminal (and tmux on Windows) with it.

---

## 🤝 Contributing

Internals, parallelism, caching and how to add a model are documented in **[./Docs/DEVELOPMENT.md](./Docs/DEVELOPMENT.md)**.

## 📜 License

[MIT](LICENSE). Model weights keep their own licences: notably **REVE** (Responsible Use License) and **LUNA** (CC BY-ND 4.0). BrainOmni's source is vendored in [`Models/BrainOmni/`](Models/BrainOmni/).
