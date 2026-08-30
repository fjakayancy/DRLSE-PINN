from __future__ import annotations

import torch
import torch.nn.functional as F

from src.kvasir_dataset import IGNORE_INDEX


def make_ce_class_weights(
    num_classes: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.ones((num_classes,), device=device, dtype=dtype)


def one_hot_targets(masks: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    valid = masks != IGNORE_INDEX
    safe = masks.clone()
    safe[~valid] = 0
    one_hot = F.one_hot(safe.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    one_hot = one_hot * valid.unsqueeze(1).float()
    return one_hot, valid.unsqueeze(1).float()


def semantic_ce_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    return F.cross_entropy(logits, masks.long(), weight=class_weights, ignore_index=IGNORE_INDEX)


def multiclass_dice_loss(logits: torch.Tensor, masks: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    target, valid = one_hot_targets(masks, logits.size(1))
    probs = probs * valid
    dims = (0, 2, 3)
    intersection = torch.sum(probs * target, dim=dims)
    denominator = torch.sum(probs, dim=dims) + torch.sum(target, dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    present = torch.sum(target, dim=dims) > 0
    if present.any():
        dice = dice[present]
    return 1.0 - dice.mean()


def total_unet_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    lambda_ce: float,
    lambda_dice: float,
    ce_class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    loss_ce = semantic_ce_loss(logits, masks, ce_class_weights)
    loss_dice = multiclass_dice_loss(logits, masks)
    loss = lambda_ce * loss_ce + lambda_dice * loss_dice
    return loss, {
        "loss_total": loss.detach(),
        "loss_ce": loss_ce.detach(),
        "loss_dice": loss_dice.detach(),
    }
