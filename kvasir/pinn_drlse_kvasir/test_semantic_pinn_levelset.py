from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.metrics import SegmentationMeter
from src.semantic_unet import MultiClassPINNLevelSetUNet, final_phi
from src.utils import get_device, load_checkpoint
from src.visualization import save_full_resolution_segmentation
from src.kvasir_dataset import DEFAULT_DATA_DIR, NUM_CLASSES, create_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DRLSE-PINN U-Net with CNN Level Set Loss on the Kvasir-SEG test split and export all predictions."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/kvasir_drlse_levelset_loss/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/kvasir_drlse_levelset_loss/test_results"))
    parser.add_argument("--image-height", type=int, default=None)
    parser.add_argument("--image-width", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overlay-alpha", type=float, default=0.55)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if not 0.0 <= args.overlay_alpha <= 1.0:
        raise ValueError("--overlay-alpha must be between 0 and 1.")

    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint.get("config", {})
    image_height = args.image_height or int(config.get("image_height", 256))
    image_width = args.image_width or int(config.get("image_width", 256))
    base_channels = args.base_channels or int(config.get("base_channels", 32))
    num_steps = args.num_steps or int(config.get("num_steps", 5))
    refinement_step_size = float(config.get("refinement_step_size", 1.0))
    logit_scale = float(config.get("logit_scale", 8.0))
    split_dir = args.split_dir or config.get("split_dir", None)
    split_dir = Path(split_dir) if split_dir not in {None, "None", ""} else None

    dataset = create_dataset(
        args.data_dir,
        args.split,
        image_height,
        image_width,
        max_samples=args.max_samples,
        split_dir=split_dir,
        augment=False,
    )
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meter = SegmentationMeter(NUM_CLASSES)
    records: list[dict[str, str]] = []
    sample_offset = 0

    for images, masks in tqdm(loader, desc=f"Test {args.split}"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        phi_seq = model(images)
        meter.update(phi_seq, masks, logit_scale)

        pred_batch = torch.argmax(final_phi(phi_seq) * logit_scale, dim=1).cpu().numpy().astype(np.uint8)
        for batch_index, pred in enumerate(pred_batch):
            image_path = dataset.samples[sample_offset + batch_index][0]
            class_id_path, color_path, overlay_path = save_full_resolution_segmentation(
                image_path,
                pred,
                args.output_dir / "predictions",
                args.split,
                overlay_alpha=args.overlay_alpha,
            )
            records.append(
                {
                    "sample_id": image_path.stem,
                    "source_image": str(image_path),
                    "class_ids": str(class_id_path),
                    "color_mask": str(color_path),
                    "overlay": str(overlay_path),
                }
            )
        sample_offset += len(pred_batch)

    metrics = meter.compute()
    metric_row = {
        "split": args.split,
        "num_samples": float(len(dataset)),
        "miou": metrics["miou"],
        "mean_dice": metrics["mean_dice"],
        "recall": metrics["recall"],
        "checkpoint": str(args.checkpoint),
        "data_dir": str(args.data_dir),
        "split_dir": str(split_dir) if split_dir is not None else "",
    }

    metrics_path = args.output_dir / f"{args.split}_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_row.keys()))
        writer.writeheader()
        writer.writerow(metric_row)

    manifest_path = args.output_dir / f"{args.split}_prediction_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"test metrics saved to: {metrics_path.resolve()}")
    print(f"prediction manifest saved to: {manifest_path.resolve()}")
    print(metric_row)


if __name__ == "__main__":
    main()
