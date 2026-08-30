from __future__ import annotations

import argparse
from pathlib import Path

from src.lars_dataset import DEFAULT_DATA_DIR, create_dataset, find_lars_root


EXPECTED_COUNTS = {"train": 2242, "val": 280, "test": 281}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify prepared LaRS 5-class semantic segmentation data.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_lars_root(args.data_dir)
    print(f"LaRS 5-class root: {root.resolve()}")
    for split, expected in EXPECTED_COUNTS.items():
        dataset = create_dataset(root, split, args.image_height, args.image_width, augment=False)
        count = len(dataset)
        status = "OK" if count == expected else f"expected {expected}"
        print(f"{split:>5}: {count:4d} samples ({status})")
    print("LaRS 5-class directory structure is readable.")


if __name__ == "__main__":
    main()
