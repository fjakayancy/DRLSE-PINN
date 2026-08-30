from __future__ import annotations

import argparse
from pathlib import Path

from src.kvasir_dataset import DEFAULT_DATA_DIR, create_dataset, find_kvasir_root


EXPECTED_COUNTS = {"train": 800, "val": 100, "test": 100}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify prepared Kvasir-SEG binary polyp segmentation data.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_kvasir_root(args.data_dir)
    print(f"Kvasir-SEG root: {root.resolve()}")
    for split, expected in EXPECTED_COUNTS.items():
        dataset = create_dataset(root, split, args.image_height, args.image_width, split_dir=args.split_dir, augment=False)
        count = len(dataset)
        status = "OK" if count == expected else f"expected {expected}"
        print(f"{split:>5}: {count:4d} samples ({status})")
    print("Kvasir-SEG directory structure is readable.")
    print("classes: 0=background, 1=polyp")


if __name__ == "__main__":
    main()
