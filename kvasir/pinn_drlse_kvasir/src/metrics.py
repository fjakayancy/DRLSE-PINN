from __future__ import annotations

import torch

from src.semantic_unet import final_phi
from src.kvasir_dataset import IGNORE_INDEX, NUM_CLASSES


class SegmentationMeter:
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        self.num_classes = num_classes
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    @torch.no_grad()
    def update(
        self,
        phi_seq: torch.Tensor,
        masks: torch.Tensor,
        logit_scale: float,
    ) -> None:
        phi = final_phi(phi_seq)
        logits = phi * logit_scale
        pred = torch.argmax(logits, dim=1)
        valid = masks != IGNORE_INDEX
        y_true = masks[valid].detach().cpu().long()
        y_pred = pred[valid].detach().cpu().long()
        idx = y_true * self.num_classes + y_pred
        hist = torch.bincount(idx, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)
        self.confusion += hist.double()

    def compute(self) -> dict[str, float]:
        hist = self.confusion
        diag = torch.diag(hist)
        gt = hist.sum(dim=1)
        pred = hist.sum(dim=0)
        union = gt + pred - diag
        iou = diag / torch.clamp(union, min=1.0)
        recall = diag / torch.clamp(gt, min=1.0)
        dice = 2.0 * diag / torch.clamp(gt + pred, min=1.0)
        present = gt > 0
        return {
            "miou": float(iou[present].mean()) if present.any() else 0.0,
            "mean_dice": float(dice[present].mean()) if present.any() else 0.0,
            "recall": float(recall[present].mean()) if present.any() else 0.0,
        }
