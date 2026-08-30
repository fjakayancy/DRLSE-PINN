from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt

from src.kvasir_dataset import DEFAULT_DATA_DIR
from train_semantic_pinn_levelset import train_once


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Kvasir-SEG binary CNN Level Set Loss + DRLSE-PDE ablation experiments.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/kvasir_drlse_levelset_loss_ablation"))
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=5)
    parser.add_argument("--refinement-step-size", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--edge-beta", type=float, default=50.0)
    parser.add_argument("--edge-sigma", type=float, default=1.0)
    parser.add_argument("--level-set-epsilon", type=float, default=0.05)
    parser.add_argument("--pde-band-width", type=float, default=0.90)
    parser.add_argument("--drlse-mu", type=float, default=0.2)
    parser.add_argument("--drlse-lambda-edge", type=float, default=1.0)
    parser.add_argument("--drlse-epsilon", type=float, default=1.5)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cases = [
        {
            "name": "baseline_ce_dice",
            "lambda_ce": 1.0,
            "lambda_dice": 1.0,
            "lambda_ls": 0.0,
            "lambda_pde": 0.0,
        },
        {
            "name": "ce_dice_ls",
            "lambda_ce": 1.0,
            "lambda_dice": 1.0,
            "lambda_ls": 0.2,
            "lambda_pde": 0.0,
        },
        {
            "name": "drlse_pde_only",
            "lambda_ce": 1.0,
            "lambda_dice": 1.0,
            "lambda_ls": 0.0,
            "lambda_pde": 0.1,
        },
        {
            "name": "ls_drlse_full",
            "lambda_ce": 1.0,
            "lambda_dice": 1.0,
            "lambda_ls": 0.2,
            "lambda_pde": 0.1,
        },
    ]

    rows: list[dict[str, str]] = []
    for case in cases:
        run_args = SimpleNamespace(
            data_dir=args.data_dir,
            split_dir=args.split_dir,
            output_dir=args.output_dir / case["name"],
            image_height=args.image_height,
            image_width=args.image_width,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=1e-3,
            base_channels=args.base_channels,
            num_steps=args.num_steps,
            refinement_step_size=args.refinement_step_size,
            num_workers=args.num_workers,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            sdf_truncation=20.0,
            logit_scale=8.0,
            level_set_epsilon=args.level_set_epsilon,
            warmup_epochs=min(5, args.epochs),
            dt=1.0,
            edge_beta=args.edge_beta,
            edge_sigma=args.edge_sigma,
            balloon=0.0,
            pde_band_width=args.pde_band_width,
            drlse_mu=args.drlse_mu,
            drlse_lambda_edge=args.drlse_lambda_edge,
            drlse_epsilon=args.drlse_epsilon,
            **case,
        )
        result = train_once(run_args, run_args.output_dir)
        rows.append(
            {
                "case": case["name"],
                "lambda_ce": str(case["lambda_ce"]),
                "lambda_dice": str(case["lambda_dice"]),
                "lambda_ls": str(case["lambda_ls"]),
                "lambda_pde": str(case["lambda_pde"]),
                "best_miou": f"{result['best_miou']:.6f}",
                "last_mean_dice": f"{result['last_mean_dice']:.6f}",
                "last_ls_loss": f"{result['last_ls_loss']:.6f}",
                "last_pde_loss": f"{result['last_pde_loss']:.6f}",
                "last_recall": f"{result['last_recall']:.6f}",
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "ablation_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_ablation(rows, args.output_dir / "ablation_bar.png")
    print(f"ablation results saved to: {csv_path.resolve()}")


def plot_ablation(rows: list[dict[str, str]], output_path: Path) -> None:
    names = [row["case"] for row in rows]
    miou = [float(row["best_miou"]) for row in rows]
    dice = [float(row["last_mean_dice"]) for row in rows]
    ls_loss = [float(row["last_ls_loss"]) for row in rows]
    recall = [float(row["last_recall"]) for row in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].bar(names, miou, color="tab:green")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_title("Best validation mIoU")

    axes[0, 1].bar(names, dice, color="tab:blue")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_title("Mean Dice")

    axes[1, 0].bar(names, recall, color="tab:purple")
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_title("Recall")

    axes[1, 1].bar(names, ls_loss, color="tab:orange")
    axes[1, 1].set_title("Level Set loss")

    for axis in axes.ravel():
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
