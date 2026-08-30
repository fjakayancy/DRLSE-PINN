from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.kvasir_dataset import KVASIR_CLASSES, colorize_mask, denormalize_image


def save_full_resolution_segmentation(
    image_path: Path,
    pred: np.ndarray,
    output_dir: Path,
    split: str,
    overlay_alpha: float = 0.55,
) -> tuple[Path, Path, Path]:
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    pred_image = Image.fromarray(pred.astype(np.uint8), mode="L")
    pred_image = pred_image.resize(original.size, resample=Image.Resampling.NEAREST)
    pred_full = np.asarray(pred_image, dtype=np.uint8)
    color_image = Image.fromarray(colorize_mask(pred_full), mode="RGB")
    overlay = Image.blend(original, color_image, alpha=overlay_alpha)

    sample_id = image_path.stem
    class_id_path = output_dir / "class_ids" / split / f"{sample_id}_pred_classIds.png"
    color_path = output_dir / "color_masks" / split / f"{sample_id}_pred_color.png"
    overlay_path = output_dir / "overlays" / split / f"{sample_id}_pred_overlay.png"

    for path in (class_id_path, color_path, overlay_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    pred_image.save(class_id_path)
    color_image.save(color_path)
    overlay.save(overlay_path)
    return class_id_path, color_path, overlay_path


def save_prediction_figure(
    image: torch.Tensor,
    target: torch.Tensor,
    pred: torch.Tensor,
    phi: torch.Tensor,
    output_path: Path,
    title: str,
) -> None:
    image_np = denormalize_image(image)
    target_np = target.detach().cpu().numpy().astype(np.uint8)
    pred_np = pred.detach().cpu().numpy().astype(np.uint8)
    error = (target_np != pred_np) & (target_np != 255)

    present_classes = [int(c) for c in np.unique(target_np) if c != 255 and c < len(KVASIR_CLASSES)]
    chosen = present_classes[:2] if present_classes else [int(pred_np[pred_np != 255][0]) if np.any(pred_np != 255) else 0]

    columns = 5 + len(chosen)
    fig, axes = plt.subplots(1, columns, figsize=(3.0 * columns, 3.2))
    col = 0
    axes[col].imshow(image_np)
    axes[col].set_title("image")
    col += 1
    axes[col].imshow(colorize_mask(target_np))
    axes[col].set_title("gt mask")
    col += 1
    axes[col].imshow(colorize_mask(pred_np))
    axes[col].set_title("pred mask")
    col += 1
    axes[col].imshow(error, cmap="gray")
    axes[col].set_title("error")
    col += 1

    for class_id in chosen:
        phi_c = phi[class_id].detach().cpu().numpy()
        axes[col].imshow(phi_c, cmap="coolwarm", vmin=-1, vmax=1)
        try:
            axes[col].contour(phi_c, levels=[0], colors="lime", linewidths=1)
        except Exception:
            pass
        axes[col].set_title(f"phi {KVASIR_CLASSES[class_id]}")
        col += 1

    axes[col].imshow(image_np)
    for class_id in chosen:
        phi_c = phi[class_id].detach().cpu().numpy()
        try:
            axes[col].contour(phi_c, levels=[0], linewidths=1.2)
        except Exception:
            pass
    axes[col].set_title("zero contours")

    for axis in axes:
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def save_mask_sample_figure(samples: list[tuple[torch.Tensor, torch.Tensor]], output_path: Path) -> None:
    rows = len(samples)
    fig, axes = plt.subplots(rows, 2, figsize=(7.0, 3.2 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    for row, (image, mask) in enumerate(samples):
        axes[row, 0].imshow(denormalize_image(image))
        axes[row, 0].set_title("image")
        axes[row, 1].imshow(colorize_mask(mask.numpy().astype(np.uint8)))
        axes[row, 1].set_title("semantic mask")
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
