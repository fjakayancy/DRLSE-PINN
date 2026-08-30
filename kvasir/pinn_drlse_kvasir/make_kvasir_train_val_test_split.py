from __future__ import annotations

import argparse
from pathlib import Path

from src.kvasir_dataset import DEFAULT_DATA_DIR, find_kvasir_root, write_default_split_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write deterministic train/val/test split files for Kvasir-SEG.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_kvasir_root(args.data_dir)
    output_dir = args.output_dir or (root / "splits")
    counts = write_default_split_files(root, output_dir)
    print(f"Kvasir-SEG split files written to: {output_dir.resolve()}")
    for split in ("train", "val", "test"):
        print(f"{split:>5}: {counts[split]} samples")


if __name__ == "__main__":
    main()
