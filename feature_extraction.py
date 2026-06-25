"""
feature_extraction.py

Extracts EEG features used for depression classification:
    - Alpha band power   (8-13 Hz)
    - Beta band power    (13-30 Hz)
    - Gamma band power   (>30 Hz)
    - Lempel-Ziv Complexity (LZC)

Usage:
    python feature_extraction.py --input_dir ../data/csv --output_csv ../data/features.csv

Requires:
    pip install numpy pandas scipy
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.signal import welch

SAMPLING_RATE = 256  # Hz - adjust to match your EEG device / dataset

BANDS = {
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),  # upper bound capped for typical scalp EEG
}


def band_power(signal: np.ndarray, fs: int, band: tuple) -> float:
    """Computes average power of a signal within a given frequency band using Welch's method."""
    freqs, psd = welch(signal, fs=fs, nperseg=min(len(signal), fs * 2))
    band_freqs = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(band_freqs):
        return 0.0
    return float(np.trapz(psd[band_freqs], freqs[band_freqs]))


def binarize_signal(signal: np.ndarray) -> str:
    """Converts a continuous signal into a binary string relative to its median, for LZC."""
    median = np.median(signal)
    return "".join("1" if x > median else "0" for x in signal)


def lempel_ziv_complexity(binary_seq: str) -> float:
    """
    Computes the normalized Lempel-Ziv Complexity (LZC) of a binary sequence.

    LZC quantifies signal regularity/randomness: lower values indicate more
    repetitive, less complex signals, which prior literature associates with
    depressive states.
    """
    n = len(binary_seq)
    if n == 0:
        return 0.0

    i, complexity, k = 0, 1, 1
    sub_strings = set()
    while True:
        if i + k > n:
            break
        sub_str = binary_seq[i:i + k]
        if sub_str in sub_strings:
            k += 1
        else:
            sub_strings.add(sub_str)
            complexity += 1
            i += k
            k = 1
        if i + k > n:
            break

    # Normalize by theoretical max complexity for sequence length n
    normalization = n / np.log2(n) if n > 1 else 1
    return complexity / normalization if normalization else 0.0


def extract_features_from_csv(csv_path: str, fs: int = SAMPLING_RATE) -> dict:
    """Extracts band-power and LZC features for every numeric channel column in a CSV file."""
    df = pd.read_csv(csv_path)
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    features = {}
    for col in numeric_cols:
        signal = df[col].dropna().values
        if len(signal) < fs:  # skip channels with too little data
            continue

        for band_name, band_range in BANDS.items():
            features[f"{col}_{band_name}_power"] = band_power(signal, fs, band_range)

        binary_seq = binarize_signal(signal)
        features[f"{col}_lzc"] = lempel_ziv_complexity(binary_seq)

    return features


def build_feature_dataset(input_dir: str, output_csv: str) -> None:
    rows = []
    for label in ("healthy", "depressed"):
        label_dir = os.path.join(input_dir, label)
        csv_files = glob.glob(os.path.join(label_dir, "*.csv"))
        print(f"[{label}] Extracting features from {len(csv_files)} files")

        for csv_path in csv_files:
            features = extract_features_from_csv(csv_path)
            features["label"] = 1 if label == "depressed" else 0
            features["source_file"] = os.path.basename(csv_path)
            rows.append(features)

    feature_df = pd.DataFrame(rows)
    feature_df.to_csv(output_csv, index=False)
    print(f"Saved feature dataset: {output_csv} ({len(feature_df)} samples)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract EEG features (band power + LZC).")
    parser.add_argument("--input_dir", default="../data/csv", help="Directory with 'healthy' and 'depressed' subfolders of per-sample CSVs")
    parser.add_argument("--output_csv", default="../data/features.csv", help="Path to save the combined feature dataset")
    args = parser.parse_args()

    build_feature_dataset(args.input_dir, args.output_csv)
