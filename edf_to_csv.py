"""
edf_to_csv.py

Converts raw EEG .edf recordings into structured CSV files for downstream
feature extraction and model training.

Usage:
    python edf_to_csv.py --input_dir ../data/raw --output_dir ../data/csv

Requires:
    pip install mne pandas numpy
"""

import argparse
import os
import glob
import pandas as pd

try:
    import mne
except ImportError:
    raise ImportError(
        "This script requires the 'mne' library to read .edf files. "
        "Install it with: pip install mne"
    )


def convert_edf_to_csv(edf_path: str, output_dir: str) -> str:
    """Reads a single .edf file and writes its channel data to a CSV file."""
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    df = raw.to_data_frame()

    base_name = os.path.splitext(os.path.basename(edf_path))[0]
    out_path = os.path.join(output_dir, f"{base_name}.csv")
    df.to_csv(out_path, index=False)
    return out_path


def process_directory(input_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    for label in ("healthy", "depressed"):
        label_input_dir = os.path.join(input_dir, label)
        label_output_dir = os.path.join(output_dir, label)
        os.makedirs(label_output_dir, exist_ok=True)

        edf_files = glob.glob(os.path.join(label_input_dir, "*.edf"))
        print(f"[{label}] Found {len(edf_files)} .edf files")

        for edf_path in edf_files:
            try:
                out_path = convert_edf_to_csv(edf_path, label_output_dir)
                print(f"  Converted: {edf_path} -> {out_path}")
            except Exception as exc:
                print(f"  Failed to convert {edf_path}: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert EEG .edf files to CSV.")
    parser.add_argument("--input_dir", default="../data/raw", help="Directory containing 'healthy' and 'depressed' subfolders of .edf files")
    parser.add_argument("--output_dir", default="../data/csv", help="Directory to write converted CSV files")
    args = parser.parse_args()

    process_directory(args.input_dir, args.output_dir)
