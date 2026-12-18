"""
EEG-FM-Analyzer demo: how do EEG foundation models "see" a sleep dataset?

    1. Load ds006576 (REM sleep and memory) from EEGDash and fix its channel names
    2. Clean each recording and cut it into 2 s windows
    3. Encode the windows with each model and plot a UMAP of the embeddings

Run from the repository root:   python demo.py
Outputs go to PreProcessed-Datasets/DS006576/ and Model-Benchmarks/<model>/
"""
import traceback

import mne

from preprocessing import DatasetManager
from models_bench import BenchBrainomni, BenchLabram, BenchBENDR, BenchBIOT, BenchEEGPT, BenchREVE, BenchLUNA, BenchCBraMod
from braindecode.datasets import BaseConcatDataset

from eegdash.dataset.bids_dataset import _COMPANION_FILES
_COMPANION_FILES[".vhdr"] = [".eeg", ".vmrk"]   # o ds006576 usa .eeg, nunca .dat
# EEGDash sempre tenta baixar os trẽs complementos: .eeg, .vmrk e .dat. Isso faz demorar mais tentando encontrar o arquivo certo.

DATASET = "ds006576"
OUTPUT_DIR = DATASET.upper()
MODELS = [BenchBrainomni, BenchLabram, BenchBENDR, BenchBIOT, BenchEEGPT, BenchREVE, BenchLUNA, BenchCBraMod]
SUBJECT_LIMIT = 40
DATA_DIR = "D:/data"   # where the raw datasets are downloaded

def fix_channels(raw: mne.io.Raw) -> mne.io.Raw:
    """ "EEG_Fp1" -> "Fp1", so the names match the 10-20 montage """
    raw.rename_channels({ch: ch.split('_')[-1] for ch in raw.ch_names})
    return raw


if __name__ == "__main__":
    # 1-2. Load, clean and window
    manager = DatasetManager(data_dir=DATA_DIR)
    manager.load_eegdash_dataset(DATASET)

    #subjects = sorted({rec.description["subject"] for rec in manager.dataset.datasets})[:SUBJECT_LIMIT]
    #manager.dataset = BaseConcatDataset([rec for rec in manager.dataset.datasets if rec.description["subject"] in subjects])

    #manager.inspect_dataset()
    manager.preprocess_and_window(
        output_dir=OUTPUT_DIR,
        channels_treatment=fix_channels,
        montage="colin27_1020",
        l_freq=0.1, h_freq=100,    # band-pass
        notch_freqs=[60],     # power line
        treat_artifacts=False,    # No ICA
        bad_ch_tolerance=0.2,
        down_freq=256,            # Hz
        window_size=512,          # 512 samples / 256 Hz = 2 s
        n_jobs=2,
        overwrite=False
    )

    # 3. One UMAP per model (one point per window)
    windows_path = f"./PreProcessed-Datasets/{OUTPUT_DIR}/PreProcessed-EEG"
    for model_class in MODELS:
        try:
            bench = model_class(windows_path, OUTPUT_DIR)
            #bench.use_latent_space("windows")
            #bench.umap()
            bench.use_latent_space("avg", group_by="subject", norm_embeddings=True)
            bench.umap()
        except Exception as e:  # e.g. BIOT needs bipolar channels: logged in Model-Benchmarks/<model>/warnings.txt
            model_class.log_warning(OUTPUT_DIR, f"Model skipped: {type(e).__name__}: {e}", level="ERROR", details=traceback.format_exc())
