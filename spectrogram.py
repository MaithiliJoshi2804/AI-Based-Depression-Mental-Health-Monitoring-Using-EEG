"""
spectrogram.py

Converts EEG channel signals into spectrogram images (224x224 RGB), the
input format expected by the MobileNetV2-based classifier.

Usage:
    python spectrogram.py --input_dir ../data/csv --output_dir ../data/spectrograms

Requires:
    pip install numpy pandas scipy matplotlib pillow
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import spectrogram

SAMPLING_RATE = 256  # Hz - adjust to match your EEG device / dataset
IMAGE_SIZE = (224, 224)  # MobileNetV2 expected input size


def signal_to_spectrogram_image(signal: np.ndarray, fs: int, output_path: str) -> None:
    """Generates and saves a spectrogram image for a single EEG channel signal."""
    freqs, times, sxx = spectrogram(signal, fs=fs)

    fig = plt.figure(figsize=(2.24, 2.24), dpi=100)  # -> 224x224 px
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.pcolormesh(times, freqs, 10 * np.log10(sxx + 1e-10), shading="auto")
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def process_csv_file(csv_path: str, output_dir: str, fs: int = SAMPLING_RATE) -> None:
    df = pd.read_csv(csv_path)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    base_name = os.path.splitext(os.path.basename(csv_path))[0]

    # Average across channels for a single representative spectrogram per sample.
    # (Swap this for per-channel spectrograms if your model expects multi-channel input.)
    if len(numeric_cols) == 0:
        print(f"  Skipping {csv_path}: no numeric channels found")
        return

    combined_signal = df[numeric_cols].mean(axis=1).dropna().values
    out_path = os.path.join(output_dir, f"{base_name}.png")
    signal_to_spectrogram_image(combined_signal, fs, out_path)
    print(f"  Saved spectrogram: {out_path}")


def process_directory(input_dir: str, output_dir: str) -> None:
    for label in ("healthy", "depressed"):
        label_input_dir = os.path.join(input_dir, label)
        label_output_dir = os.path.join(output_dir, label)
        os.makedirs(label_output_dir, exist_ok=True)

        csv_files = glob.glob(os.path.join(label_input_dir, "*.csv"))
        print(f"[{label}] Generating spectrograms for {len(csv_files)} files")

        for csv_path in csv_files:
            process_csv_file(csv_path, label_output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate spectrogram images from EEG CSV data.")
    parser.add_argument("--input_dir", default="../data/csv", help="Directory with 'healthy' and 'depressed' subfolders of CSVs")
    parser.add_argument("--output_dir", default="../data/spectrograms", help="Directory to save spectrogram images")
    args = parser.parse_args()

    process_directory(args.input_dir, args.output_dir)
