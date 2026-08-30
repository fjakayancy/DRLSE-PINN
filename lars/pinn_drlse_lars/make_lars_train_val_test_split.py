from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from src.lars_dataset import DEFAULT_DATA_DIR, find_lars_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild LaRS train/val/test split files from existing images and masks.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_lars_root(args.data_dir)
    output_dir = args.output_dir or (root / "splits")
    existing = root / "splits"
    if output_dir.resolve() == existing.resolve():
        print(f"Existing LaRS split files are already available at: {existing}")
        for split in ("train", "val", "test"):
            ids = (existing / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            print(f"{split:>5}: {len(ids)} samples")
        return

    sample_ids = []
    for split in ("train", "val", "test"):
        for image_path in (root / "images" / split).glob("*.jpg"):
            sample_ids.append(image_path.stem)
    rng = random.Random(args.seed)
    rng.shuffle(sample_ids)
    total = len(sample_ids)
    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    train_count = round(total * args.train_ratio / ratio_sum)
    val_count = round(total * args.val_ratio / ratio_sum)
    splits = {
        "train": sorted(sample_ids[:train_count]),
        "val": sorted(sample_ids[train_count : train_count + val_count]),
        "test": sorted(sample_ids[train_count + val_count :]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, ids in splits.items():
        (output_dir / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"{split:>5}: {len(ids)} samples -> {output_dir / (split + '.txt')}")


if __name__ == "__main__":
    main()
