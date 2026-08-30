from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.metrics import SegmentationMeter
from src.multiclass_pinn_losses import make_ce_class_weights, total_pinn_loss
from src.semantic_unet import MultiClassPINNLevelSetUNet, count_parameters
from src.utils import get_device, save_checkpoint, save_metrics_csv, serializable_config, set_seed
from src.kvasir_dataset import DEFAULT_DATA_DIR, NUM_CLASSES, create_train_dataset, create_val_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DRLSE-PINN U-Net with CNN Level Set Loss on Kvasir-SEG binary polyp segmentation.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/kvasir_drlse_levelset_loss"))
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=5)
    parser.add_argument("--refinement-step-size", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--sdf-truncation", type=float, default=20.0)
    parser.add_argument("--logit-scale", type=float, default=8.0)
    parser.add_argument("--lambda-ce", type=float, default=1.0)
    parser.add_argument("--lambda-dice", type=float, default=1.0)
    parser.add_argument("--lambda-ls", type=float, default=0.2)
    parser.add_argument("--lambda-pde", type=float, default=0.1)
    parser.add_argument("--level-set-epsilon", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--edge-beta", type=float, default=50.0)
    parser.add_argument("--edge-sigma", type=float, default=1.0)
    parser.add_argument("--balloon", type=float, default=0.0)
    parser.add_argument("--pde-band-width", type=float, default=0.90)
    parser.add_argument("--drlse-mu", type=float, default=0.2)
    parser.add_argument("--drlse-lambda-edge", type=float, default=1.0)
    parser.add_argument("--drlse-epsilon", type=float, default=1.5)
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

    model = MultiClassPINNLevelSetUNet(
        in_channels=3,
        num_classes=NUM_CLASSES,
        base_channels=args.base_channels,
        num_steps=args.num_steps,
        refinement_step_size=args.refinement_step_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    print(f"train samples: {len(train_dataset)}")
    print(f"val samples:   {len(val_dataset)}")
    print(f"num classes:   {NUM_CLASSES}")
    if args.split_dir is not None:
        print(f"split dir:     {args.split_dir}")
    print(f"parameters:    {count_parameters(model):,}")
    print(
        "loss weights: "
        f"ce={args.lambda_ce}, dice={args.lambda_dice}, ls={args.lambda_ls}, "
        f"pde={args.lambda_pde}"
    )
    print(f"input size:     {args.image_height} x {args.image_width}")
    print(f"model:          shared-weight iterative head with U-Net skip connections")
    print(f"refine step:    {args.refinement_step_size}")
    print(f"level set eps:  {args.level_set_epsilon}")
    print(
        "drlse params:   "
        f"mu={args.drlse_mu}, lambda_edge={args.drlse_lambda_edge}, "
        f"epsilon={args.drlse_epsilon}, edge_sigma={args.edge_sigma}"
    )
    print(f"warmup epochs:  {args.warmup_epochs}")

    best_miou = float("-inf")
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(model, train_loader, optimizer, device, args, epoch)
        val_stats = evaluate_model(model, val_loader, device, args, epoch)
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
        "last_ls_loss": history[-1]["val_ls_loss"],
        "last_pde_loss": history[-1]["val_pde_loss"],
    }


def effective_loss_weights(args: argparse.Namespace, epoch: int | None) -> tuple[float, float, float, float]:
    if epoch is not None and epoch <= args.warmup_epochs:
        return args.lambda_ce, args.lambda_dice, 0.0, 0.0
    return (
        args.lambda_ce,
        args.lambda_dice,
        args.lambda_ls,
        args.lambda_pde,
    )


def train_one_epoch(
    model: MultiClassPINNLevelSetUNet,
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
        "ls": 0.0,
        "pde": 0.0,
    }
    progress = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
    ce_class_weights = make_ce_class_weights(
        NUM_CLASSES,
        device=device,
    )
    lambda_ce, lambda_dice, lambda_ls, lambda_pde = effective_loss_weights(args, epoch)
    for images, masks in progress:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        phi_seq = model(images)
        loss, parts = total_pinn_loss(
            phi_seq,
            images,
            masks,
            lambda_ce,
            lambda_dice,
            lambda_ls,
            lambda_pde,
            args.logit_scale,
            args.sdf_truncation,
            args.dt,
            args.edge_beta,
            args.balloon,
            args.pde_band_width,
            ce_class_weights,
            level_set_epsilon=args.level_set_epsilon,
            edge_sigma=args.edge_sigma,
            drlse_mu=args.drlse_mu,
            drlse_lambda_edge=args.drlse_lambda_edge,
            drlse_epsilon=args.drlse_epsilon,
        )
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        totals["loss"] += loss.item() * batch_size
        totals["ce"] += parts["loss_ce"].item() * batch_size
        totals["dice"] += parts["loss_dice"].item() * batch_size
        totals["ls"] += parts["loss_ls"].item() * batch_size
        totals["pde"] += parts["loss_pde"].item() * batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}")

    n = len(loader.dataset)
    return {
        "train_loss": totals["loss"] / n,
        "train_ce_loss": totals["ce"] / n,
        "train_dice_loss": totals["dice"] / n,
        "train_ls_loss": totals["ls"] / n,
        "train_pde_loss": totals["pde"] / n,
    }


@torch.no_grad()
def evaluate_model(
    model: MultiClassPINNLevelSetUNet,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int | None = None,
) -> dict[str, float]:
    model.eval()
    meter = SegmentationMeter(NUM_CLASSES)
    totals = {
        "loss": 0.0,
        "ce": 0.0,
        "dice": 0.0,
        "ls": 0.0,
        "pde": 0.0,
    }
    ce_class_weights = make_ce_class_weights(
        NUM_CLASSES,
        device=device,
    )
    lambda_ce, lambda_dice, lambda_ls, lambda_pde = effective_loss_weights(args, epoch)
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        phi_seq = model(images)
        loss, parts = total_pinn_loss(
            phi_seq,
            images,
            masks,
            lambda_ce,
            lambda_dice,
            lambda_ls,
            lambda_pde,
            args.logit_scale,
            args.sdf_truncation,
            args.dt,
            args.edge_beta,
            args.balloon,
            args.pde_band_width,
            ce_class_weights,
            level_set_epsilon=args.level_set_epsilon,
            edge_sigma=args.edge_sigma,
            drlse_mu=args.drlse_mu,
            drlse_lambda_edge=args.drlse_lambda_edge,
            drlse_epsilon=args.drlse_epsilon,
        )
        meter.update(phi_seq, masks, args.logit_scale)
        batch_size = images.size(0)
        totals["loss"] += loss.item() * batch_size
        totals["ce"] += parts["loss_ce"].item() * batch_size
        totals["dice"] += parts["loss_dice"].item() * batch_size
        totals["ls"] += parts["loss_ls"].item() * batch_size
        totals["pde"] += parts["loss_pde"].item() * batch_size

    n = len(loader.dataset)
    metrics = meter.compute()
    return {
        "val_loss": totals["loss"] / n,
        "val_ce_loss": totals["ce"] / n,
        "val_dice_loss": totals["dice"] / n,
        "val_ls_loss": totals["ls"] / n,
        "val_pde_loss": totals["pde"] / n,
        "val_miou": metrics["miou"],
        "val_mean_dice": metrics["mean_dice"],
        "val_recall": metrics["recall"],
    }


def save_training_curve(history: list[dict[str, float]], output_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0, 0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0, 0].set_title("Total loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, [row["val_miou"] for row in history], label="mIoU")
    axes[0, 1].plot(epochs, [row["val_mean_dice"] for row in history], label="Mean Dice")
    axes[0, 1].plot(epochs, [row["val_recall"] for row in history], label="Recall")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_title("Semantic metrics")
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, [row["val_ls_loss"] for row in history], label="Level Set loss")
    axes[1, 0].set_title("CNN Level Set loss")
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, [row["val_pde_loss"] for row in history], label="PDE")
    axes[1, 1].set_title("PDE residual")
    axes[1, 1].legend()

    for axis in axes.ravel():
        axis.grid(alpha=0.25)
        axis.set_xlabel("epoch")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
