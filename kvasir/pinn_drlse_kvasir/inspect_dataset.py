from __future__ import annotations

import argparse
from pathlib import Path

from src.visualization import save_mask_sample_figure
from src.kvasir_dataset import DEFAULT_DATA_DIR, create_train_dataset, create_val_dataset, create_test_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Kvasir-SEG binary polyp segmentation samples.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("runs/kvasir_samples.png"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    parser.add_argument("--num-samples", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_samples = max(args.num_samples, 1)
    if args.split == "train":
        dataset = create_train_dataset(args.data_dir, args.image_height, args.image_width, max_samples=max_samples, split_dir=args.split_dir)
    elif args.split == "val":
        dataset = create_val_dataset(args.data_dir, args.image_height, args.image_width, max_samples=max_samples, split_dir=args.split_dir)
    else:
        dataset = create_test_dataset(args.data_dir, args.image_height, args.image_width, max_samples=max_samples, split_dir=args.split_dir)
    samples = [dataset[i] for i in range(min(args.num_samples, len(dataset)))]
    save_mask_sample_figure(samples, args.output)
    print(f"samples saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
