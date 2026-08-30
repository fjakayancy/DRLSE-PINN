from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.semantic_unet import MultiClassPINNLevelSetUNet, final_phi
from src.utils import get_device, load_checkpoint
from src.visualization import save_full_resolution_segmentation, save_prediction_figure
from src.kvasir_dataset import (
    DEFAULT_DATA_DIR,
    IGNORE_INDEX,
    NUM_CLASSES,
    create_dataset,
    preprocess_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict binary polyp segmentation with DRLSE-PINN U-Net trained with CNN Level Set Loss.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/kvasir_drlse_levelset_loss/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/kvasir_drlse_levelset_loss/predictions"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--sample-index", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-samples", action="store_true", help="Export every image in the selected split.")
    mode.add_argument("--single-sample", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overlay-alpha", type=float, default=0.55)
    parser.add_argument("--image-height", type=int, default=None)
    parser.add_argument("--image-width", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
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
    logit_scale = float(config.get("logit_scale", 8.0))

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

    if args.all_samples and args.image is not None:
        raise ValueError("--all-samples cannot be combined with --image.")
    if args.all_samples:
        predict_all_samples(model, args, device, image_height, image_width, logit_scale)
        return

    if args.image is not None:
        pil_image = Image.open(args.image).convert("RGB")
        pil_image = pil_image.resize((image_width, image_height), resample=Image.Resampling.BILINEAR)
        image_tensor = preprocess_image(pil_image)
        target = torch.full((image_height, image_width), IGNORE_INDEX, dtype=torch.long)
        title = args.image.stem
    else:
        dataset = make_dataset(args, args.split, image_height, image_width, None)
        image_tensor, target = dataset[args.sample_index]
        title = f"kvasir_{args.split}_{args.sample_index}"

    phi_seq = model(image_tensor.unsqueeze(0).to(device))
    phi = final_phi(phi_seq).squeeze(0).cpu()
    pred = torch.argmax(phi * logit_scale, dim=0).cpu()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{title}_semantic_levelset_prediction.png"
    save_prediction_figure(image_tensor, target, pred, phi, output_path, title=title)
    print(f"prediction saved to: {output_path.resolve()}")


@torch.no_grad()
def predict_all_samples(
    model: MultiClassPINNLevelSetUNet,
    args: argparse.Namespace,
    device: torch.device,
    image_height: int,
    image_width: int,
    logit_scale: float,
) -> None:
    if not 0.0 <= args.overlay_alpha <= 1.0:
        raise ValueError("--overlay-alpha must be between 0 and 1.")
    dataset = make_dataset(args, args.split, image_height, image_width, args.max_samples)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    sample_offset = 0
    records: list[dict[str, str]] = []
    for images, _ in tqdm(loader, desc=f"Export {args.split} predictions"):
        images = images.to(device, non_blocking=True)
        pred_batch = torch.argmax(final_phi(model(images)) * logit_scale, dim=1).cpu().numpy().astype(np.uint8)
        for batch_index, pred in enumerate(pred_batch):
            image_path = dataset.samples[sample_offset + batch_index][0]
            class_id_path, color_path, overlay_path = save_full_resolution_segmentation(
                image_path,
                pred,
                args.output_dir,
                args.split,
                overlay_alpha=args.overlay_alpha,
            )
            records.append(
                {
                    "source_image": str(image_path),
                    "class_ids": str(class_id_path),
                    "color_mask": str(color_path),
                    "overlay": str(overlay_path),
                }
            )
        sample_offset += len(pred_batch)

    manifest_path = args.output_dir / f"{args.split}_prediction_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"exported {len(dataset)} {args.split} predictions to: {args.output_dir.resolve()}")
    print(f"manifest: {manifest_path.resolve()}")


def make_dataset(args: argparse.Namespace, split: str, image_height: int, image_width: int, max_samples: int | None):
    return create_dataset(args.data_dir, split, image_height, image_width, max_samples, args.split_dir, augment=False)


if __name__ == "__main__":
    main()
