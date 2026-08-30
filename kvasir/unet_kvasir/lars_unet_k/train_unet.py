from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.kvasir_dataset import DEFAULT_DATA_DIR, NUM_CLASSES, create_train_dataset, create_val_dataset
from src.losses import make_ce_class_weights, total_unet_loss
from src.metrics import SegmentationMeter
from src.unet import UNet, count_parameters
from src.utils import get_device, save_checkpoint, save_metrics_csv, serializable_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a plain U-Net baseline on Kvasir-SEG binary polyp segmentation.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/kvasir_plain_unet"))
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--lambda-ce", type=float, default=1.0)
    parser.add_argument("--lambda-dice", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_once(args, args.output_dir)


def train_once(args: argparse.Namespace, output_dir: Path) -> dict[str, float]:
    set_seed(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"device: {device}")

    train_dataset = create_train_dataset(
        args.data_dir,
        args.image_height,
        args.image_width,
        args.max_train_samples,
        args.split_dir,
    )
    val_dataset = create_val_dataset(
        args.data_dir,
        args.image_height,
        args.image_width,
        args.max_val_samples,
        args.split_dir,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    model = UNet(in_channels=3, num_classes=NUM_CLASSES, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    print(f"train samples: {len(train_dataset)}")
    print(f"val samples:   {len(val_dataset)}")
    print(f"num classes:   {NUM_CLASSES}")
    if args.split_dir is not None:
        print(f"split dir:     {args.split_dir}")
    print(f"parameters:    {count_parameters(model):,}")
    print(f"loss weights:  ce={args.lambda_ce}, dice={args.lambda_dice}")
    print(f"input size:    {args.image_height} x {args.image_width}")
    print("model:         plain U-Net, no level set head, no PDE loss")

    best_miou = float("-inf")
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(model, train_loader, optimizer, device, args, epoch)
        val_stats = evaluate_model(model, val_loader, device, args)
        scheduler.step(val_stats["val_miou"])

        row = {
            "epoch": float(epoch),
            **train_stats,
            **val_stats,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        save_metrics_csv(history, output_dir / "metrics.csv")
        save_training_curve(history, output_dir / "training_curve.png")

        print(
            f"epoch {epoch:03d}/{args.epochs}: "
            f"train_loss={row['train_loss']:.4f}, val_loss={row['val_loss']:.4f}, "
            f"mIoU={row['val_miou']:.4f}, mDice={row['val_mean_dice']:.4f}, "
            f"recall={row['val_recall']:.4f}"
        )

        checkpoint = {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "best_miou": max(best_miou, row["val_miou"]),
            "config": serializable_config(args),
        }
        save_checkpoint(checkpoint, output_dir / "last_model.pth")
        if row["val_miou"] > best_miou:
            best_miou = row["val_miou"]
            save_checkpoint(checkpoint, output_dir / "best_model.pth")

    print(f"best validation mIoU: {best_miou:.4f}")
    return {
        "best_miou": best_miou,
        "last_mean_dice": history[-1]["val_mean_dice"],
        "last_recall": history[-1]["val_recall"],
    }


def train_one_epoch(
    model: UNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float]:
    model.train()
    totals = {
        "loss": 0.0,
        "ce": 0.0,
        "dice": 0.0,
    }
    ce_class_weights = make_ce_class_weights(NUM_CLASSES, device=device)
    progress = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
    for images, masks in progress:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss, parts = total_unet_loss(
            logits,
            masks,
            args.lambda_ce,
            args.lambda_dice,
            ce_class_weights,
        )
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        totals["loss"] += loss.item() * batch_size
        totals["ce"] += parts["loss_ce"].item() * batch_size
        totals["dice"] += parts["loss_dice"].item() * batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}")

    n = len(loader.dataset)
    return {
        "train_loss": totals["loss"] / n,
        "train_ce_loss": totals["ce"] / n,
        "train_dice_loss": totals["dice"] / n,
    }


@torch.no_grad()
def evaluate_model(model: UNet, loader: DataLoader, device: torch.device, args: argparse.Namespace) -> dict[str, float]:
    model.eval()
    meter = SegmentationMeter(NUM_CLASSES)
    totals = {
        "loss": 0.0,
        "ce": 0.0,
        "dice": 0.0,
    }
    ce_class_weights = make_ce_class_weights(NUM_CLASSES, device=device)
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss, parts = total_unet_loss(
            logits,
            masks,
            args.lambda_ce,
            args.lambda_dice,
            ce_class_weights,
        )
        meter.update(logits, masks)
        batch_size = images.size(0)
        totals["loss"] += loss.item() * batch_size
        totals["ce"] += parts["loss_ce"].item() * batch_size
        totals["dice"] += parts["loss_dice"].item() * batch_size

    n = len(loader.dataset)
    metrics = meter.compute()
    return {
        "val_loss": totals["loss"] / n,
        "val_ce_loss": totals["ce"] / n,
        "val_dice_loss": totals["dice"] / n,
        "val_miou": metrics["miou"],
        "val_mean_dice": metrics["mean_dice"],
        "val_recall": metrics["recall"],
    }


def save_training_curve(history: list[dict[str, float]], output_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_title("Total loss")
    axes[0].legend()

    axes[1].plot(epochs, [row["train_ce_loss"] for row in history], label="train CE")
    axes[1].plot(epochs, [row["val_ce_loss"] for row in history], label="val CE")
    axes[1].plot(epochs, [row["train_dice_loss"] for row in history], label="train Dice")
    axes[1].plot(epochs, [row["val_dice_loss"] for row in history], label="val Dice")
    axes[1].set_title("CE and Dice losses")
    axes[1].legend()

    axes[2].plot(epochs, [row["val_miou"] for row in history], label="mIoU")
    axes[2].plot(epochs, [row["val_mean_dice"] for row in history], label="Mean Dice")
    axes[2].plot(epochs, [row["val_recall"] for row in history], label="Recall")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Validation metrics")
    axes[2].legend()

    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_xlabel("epoch")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
