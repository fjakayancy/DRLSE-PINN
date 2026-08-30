from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.kvasir_dataset import colorize_mask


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
