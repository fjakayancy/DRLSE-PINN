from __future__ import annotations

import numpy as np
import torch

from src.kvasir_dataset import IGNORE_INDEX, NUM_CLASSES


def binary_mask_to_sdf(mask: np.ndarray, truncation: float = 20.0) -> np.ndarray:
    mask_uint8 = (mask > 0).astype(np.uint8)
    if mask_uint8.max() == 0:
        return -np.ones_like(mask_uint8, dtype=np.float32)
    if mask_uint8.min() == 1:
        return np.ones_like(mask_uint8, dtype=np.float32)

    try:
        import cv2

        inside = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
        outside = cv2.distanceTransform(1 - mask_uint8, cv2.DIST_L2, 5)
    except ImportError as exc:
        raise ImportError("SDF generation requires opencv-python. Run: pip install opencv-python") from exc

    sdf = inside - outside
    sdf = np.clip(sdf, -truncation, truncation) / truncation
    return sdf.astype(np.float32)


def masks_to_multiclass_sdf(
    masks: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    truncation: float = 20.0,
) -> torch.Tensor:
    masks_np = masks.detach().cpu().numpy()
    batch_sdfs: list[np.ndarray] = []
    for mask in masks_np:
        valid = mask != IGNORE_INDEX
        class_sdfs = []
        for class_id in range(num_classes):
            binary = ((mask == class_id) & valid).astype(np.uint8)
            class_sdfs.append(binary_mask_to_sdf(binary, truncation=truncation))
        batch_sdfs.append(np.stack(class_sdfs, axis=0))
    return torch.from_numpy(np.stack(batch_sdfs, axis=0))
