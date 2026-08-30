from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.metrics import SegmentationMeter
from src.semantic_unet import MultiClassPINNLevelSetUNet
from src.utils import get_device, load_checkpoint
from src.kvasir_dataset import DEFAULT_DATA_DIR, NUM_CLASSES, create_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DRLSE-PINN U-Net trained with CNN Level Set Loss on a Kvasir-SEG split.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/kvasir_drlse_levelset_loss/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--output", type=Path, default=Path("runs/kvasir_drlse_levelset_loss/val_metrics.csv"))
    parser.add_argument("--image-height", type=int, default=None)
    parser.add_argument("--image-width", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint.get("config", {})
    image_height = args.image_height or int(config.get("image_height", 256))
    image_width = args.image_width or int(config.get("image_width", 256))
    base_channels = args.base_channels or int(config.get("base_channels", 32))
    num_steps = args.num_steps or int(config.get("num_steps", 5))
    refinement_step_size = float(config.get("refinement_step_size", 1.0))

    max_samples = args.max_samples if args.max_samples is not None else args.max_val_samples
    dataset = create_dataset(args.data_dir, args.split, image_height, image_width, max_samples, args.split_dir, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
    )

    device = get_device()
    model = MultiClassPINNLevelSetUNet(
        in_channels=3,
        num_classes=NUM_CLASSES,
        base_channels=base_channels,
        num_steps=num_steps,
        refinement_step_size=refinement_step_size,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    meter = SegmentationMeter(NUM_CLASSES)
    logit_scale = float(config.get("logit_scale", 8.0))
    for images, masks in tqdm(loader, desc=f"Evaluate {args.split}"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        phi_seq = model(images)
        meter.update(phi_seq, masks, logit_scale)

    n = len(dataset)
    metrics = meter.compute()
    row = {
        **metrics,
        "split": args.split,
        "num_samples": float(n),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(f"metrics saved to: {args.output.resolve()}")
    print(row)


if __name__ == "__main__":
    main()
