from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from src.multiclass_sdf import masks_to_multiclass_sdf
from src.semantic_unet import final_phi
from src.kvasir_dataset import IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD


def spatial_gradients(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = torch.zeros_like(field)
    gy = torch.zeros_like(field)

    gx[:, :, :, 1:-1] = 0.5 * (field[:, :, :, 2:] - field[:, :, :, :-2])
    gx[:, :, :, 0] = field[:, :, :, 1] - field[:, :, :, 0]
    gx[:, :, :, -1] = field[:, :, :, -1] - field[:, :, :, -2]

    gy[:, :, 1:-1, :] = 0.5 * (field[:, :, 2:, :] - field[:, :, :-2, :])
    gy[:, :, 0, :] = field[:, :, 1, :] - field[:, :, 0, :]
    gy[:, :, -1, :] = field[:, :, -1, :] - field[:, :, -2, :]
    return gx, gy


def divergence(vx: torch.Tensor, vy: torch.Tensor) -> torch.Tensor:
    dvx_dx, _ = spatial_gradients(vx)
    _, dvy_dy = spatial_gradients(vy)
    return dvx_dx + dvy_dy


def one_hot_targets(masks: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    valid = masks != IGNORE_INDEX
    safe = masks.clone()
    safe[~valid] = 0
    one_hot = F.one_hot(safe.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    one_hot = one_hot * valid.unsqueeze(1).float()
    return one_hot, valid.unsqueeze(1).float()


def make_ce_class_weights(
    num_classes: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.ones((num_classes,), device=device, dtype=dtype)


def semantic_ce_loss(
    phi: torch.Tensor,
    masks: torch.Tensor,
    logit_scale: float,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = phi * logit_scale
    return F.cross_entropy(logits, masks.long(), weight=class_weights, ignore_index=IGNORE_INDEX)


def multiclass_dice_loss(
    phi: torch.Tensor,
    masks: torch.Tensor,
    logit_scale: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = torch.softmax(phi * logit_scale, dim=1)
    target, valid = one_hot_targets(masks, phi.size(1))
    probs = probs * valid
    dims = (0, 2, 3)
    intersection = torch.sum(probs * target, dim=dims)
    denominator = torch.sum(probs, dim=dims) + torch.sum(target, dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    present = torch.sum(target, dim=dims) > 0
    if present.any():
        dice = dice[present]
    return 1.0 - dice.mean()


def modified_heaviside(phi: torch.Tensor, epsilon: float) -> torch.Tensor:
    if epsilon <= 0.0:
        raise ValueError("level_set_epsilon must be positive.")
    return 0.5 * (1.0 + torch.tanh(phi / epsilon))


def level_set_region_loss(
    phi: torch.Tensor,
    masks: torch.Tensor,
    logit_scale: float,
    level_set_epsilon: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Chan-Vese style level set loss from CNN probability maps.

    The paper defines the level set function for class l as phi_l = P_l - 0.5,
    where P_l is the softmax probability map. The binary ground truth G_l is
    used as the region signal instead of raw image intensity.
    """
    probs = torch.softmax(phi * logit_scale, dim=1)
    level_phi = probs - 0.5
    h_phi = modified_heaviside(level_phi, level_set_epsilon)
    target, valid = one_hot_targets(masks, phi.size(1))

    inside_weight = h_phi * valid
    outside_weight = (1.0 - h_phi) * valid
    dims = (2, 3)
    c_inside = torch.sum(target * inside_weight, dim=dims, keepdim=True) / (
        torch.sum(inside_weight, dim=dims, keepdim=True) + eps
    )
    c_outside = torch.sum(target * outside_weight, dim=dims, keepdim=True) / (
        torch.sum(outside_weight, dim=dims, keepdim=True) + eps
    )

    inside_energy = (target - c_inside).pow(2) * inside_weight
    outside_energy = (target - c_outside).pow(2) * outside_weight
    return (inside_energy.sum() + outside_energy.sum()) / (valid.sum() * phi.size(1) + eps)


def gaussian_smooth(images: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return images
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel_1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    kernel_2d = kernel_2d.expand(images.size(1), 1, -1, -1).contiguous()
    return F.conv2d(images, kernel_2d, padding=radius, groups=images.size(1))


def edge_stopping_function(images: torch.Tensor, beta: float, sigma: float = 1.0) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(device=images.device, dtype=images.dtype).unsqueeze(0)
    std = IMAGENET_STD.to(device=images.device, dtype=images.dtype).unsqueeze(0)
    image = (images * std + mean).clamp(0.0, 1.0)
    image = gaussian_smooth(image, sigma)
    gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
    gx, gy = spatial_gradients(gray)
    grad_sq = gx * gx + gy * gy
    return 1.0 / (1.0 + beta * grad_sq)


def smooth_dirac(phi: torch.Tensor, epsilon: float) -> torch.Tensor:
    if epsilon <= 0.0:
        raise ValueError("drlse_epsilon must be positive.")
    inside = phi.abs() <= epsilon
    values = (1.0 + torch.cos(math.pi * phi / epsilon)) / (2.0 * epsilon)
    return torch.where(inside, values, torch.zeros_like(phi))


def double_well_diffusion_rate(grad_norm: torch.Tensor) -> torch.Tensor:
    s = grad_norm.clamp_min(1e-6)
    small_s = torch.sin(2.0 * math.pi * s) / (2.0 * math.pi * s)
    small_s = torch.where(grad_norm < 1e-6, torch.ones_like(small_s), small_s)
    large_s = 1.0 - 1.0 / s
    return torch.where(grad_norm <= 1.0, small_s, large_s)


def drlse_rhs(
    phi: torch.Tensor,
    images: torch.Tensor,
    edge_beta: float,
    edge_sigma: float,
    balloon: float,
    drlse_mu: float,
    drlse_lambda_edge: float,
    drlse_epsilon: float,
) -> torch.Tensor:
    g = edge_stopping_function(images, beta=edge_beta, sigma=edge_sigma)
    phi_x, phi_y = spatial_gradients(phi)
    grad_norm = torch.sqrt(phi_x * phi_x + phi_y * phi_y + 1e-8)

    diffusion_rate = double_well_diffusion_rate(grad_norm)
    distance_regularization = divergence(diffusion_rate * phi_x, diffusion_rate * phi_y)

    normal_x = phi_x / grad_norm
    normal_y = phi_y / grad_norm
    dirac_phi = smooth_dirac(phi, drlse_epsilon)
    edge_length = dirac_phi * divergence(g * normal_x, g * normal_y)
    area_force = g * dirac_phi

    return drlse_mu * distance_regularization + drlse_lambda_edge * edge_length + balloon * area_force


def drlse_pde_loss(
    phi_seq: torch.Tensor,
    images: torch.Tensor,
    masks: torch.Tensor,
    target_sdf: torch.Tensor,
    dt: float,
    edge_beta: float,
    edge_sigma: float,
    balloon: float,
    band_width: float,
    drlse_mu: float,
    drlse_lambda_edge: float,
    drlse_epsilon: float,
) -> torch.Tensor:
    if phi_seq.size(1) < 2:
        return torch.zeros((), device=phi_seq.device, dtype=phi_seq.dtype)

    valid = (masks != IGNORE_INDEX).unsqueeze(1).float()
    weight = valid.expand_as(phi_seq[:, 0])
    if band_width > 0.0:
        band = (target_sdf.abs() < band_width).float()
        weight = weight * (1.0 + band)

    losses = []
    for step in range(phi_seq.size(1) - 1):
        phi_now = phi_seq[:, step]
        phi_next = phi_seq[:, step + 1]
        phi_t = (phi_next - phi_now) / dt
        rhs = drlse_rhs(
            phi_now,
            images,
            edge_beta,
            edge_sigma,
            balloon,
            drlse_mu,
            drlse_lambda_edge,
            drlse_epsilon,
        )
        residual = phi_t - rhs
        losses.append(torch.sum(residual * residual * weight) / (weight.sum() + 1e-6))
    return torch.stack(losses).mean()


def soft_boundary_from_probs(probs: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool2d(-probs, kernel_size=3, stride=1, padding=1)
    boundary = (dilated - eroded).clamp(0, 1)
    return boundary.max(dim=1, keepdim=True).values


def target_boundary_from_mask(masks: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    target, valid = one_hot_targets(masks, num_classes)
    boundary = soft_boundary_from_probs(target)
    return boundary, valid


def make_target_sdf(masks: torch.Tensor, num_classes: int, sdf_truncation: float, device: torch.device) -> torch.Tensor:
    return masks_to_multiclass_sdf(masks, num_classes=num_classes, truncation=sdf_truncation).to(device=device, dtype=torch.float32)


def total_pinn_loss(
    phi_seq: torch.Tensor,
    images: torch.Tensor,
    masks: torch.Tensor,
    lambda_ce: float,
    lambda_dice: float,
    lambda_ls: float,
    lambda_pde: float,
    logit_scale: float,
    sdf_truncation: float,
    dt: float,
    edge_beta: float,
    balloon: float,
    pde_band_width: float,
    ce_class_weights: torch.Tensor | None = None,
    level_set_epsilon: float = 0.05,
    edge_sigma: float = 1.0,
    drlse_mu: float = 0.2,
    drlse_lambda_edge: float = 1.0,
    drlse_epsilon: float = 1.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    phi = final_phi(phi_seq)

    loss_ce = semantic_ce_loss(phi, masks, logit_scale, ce_class_weights)
    loss_dice = multiclass_dice_loss(phi, masks, logit_scale)
    loss_ls = (
        level_set_region_loss(phi, masks, logit_scale, level_set_epsilon)
        if lambda_ls != 0.0
        else torch.zeros((), device=phi.device)
    )
    if lambda_pde == 0.0:
        loss_pde = torch.zeros((), device=phi.device)
    else:
        target_sdf = make_target_sdf(masks, phi.size(1), sdf_truncation, phi.device)
        loss_pde = drlse_pde_loss(
            phi_seq,
            images,
            masks,
            target_sdf,
            dt,
            edge_beta,
            edge_sigma,
            balloon,
            pde_band_width,
            drlse_mu,
            drlse_lambda_edge,
            drlse_epsilon,
        )

    loss = (
        lambda_ce * loss_ce
        + lambda_dice * loss_dice
        + lambda_ls * loss_ls
        + lambda_pde * loss_pde
    )
    return loss, {
        "loss_total": loss.detach(),
        "loss_ce": loss_ce.detach(),
        "loss_dice": loss_dice.detach(),
        "loss_ls": loss_ls.detach(),
        "loss_pde": loss_pde.detach(),
    }
