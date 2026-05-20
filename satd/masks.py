"""Binary SATD mask construction and image-space upsampling."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def minmax_normalize(scores: torch.Tensor) -> torch.Tensor:
    """Normalize scores to [0, 1] per sample."""
    min_values = scores.min(dim=1, keepdim=True).values
    max_values = scores.max(dim=1, keepdim=True).values
    denom = (max_values - min_values).clamp_min(1e-8)
    return (scores - min_values) / denom


def topk_binary_mask(scores: torch.Tensor, coverage: float) -> torch.Tensor:
    """Select top-k tokens and return a binary mask of shape [B, N]."""
    batch_size, num_tokens = scores.shape
    k = max(1, int(round(num_tokens * coverage)))
    topk = torch.topk(scores, k=k, dim=1).indices
    mask = torch.zeros_like(scores)
    mask.scatter_(1, topk, 1.0)
    return mask


def _gaussian_kernel_2d(kernel_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if kernel_size <= 1:
        return torch.ones(1, 1, 1, 1, device=device, dtype=dtype)
    if kernel_size % 2 == 0:
        raise ValueError(f"Gaussian blur kernel_size must be odd, got {kernel_size}")
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
    kernel_1d = torch.exp(-(coords**2) / (2 * max(sigma, 1e-8) ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-8)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d / kernel_2d.sum().clamp_min(1e-8)
    return kernel_2d.view(1, 1, kernel_size, kernel_size)


def apply_mask_smoothing(image_mask: torch.Tensor, smoothing_cfg: dict | None) -> torch.Tensor:
    """Blur and re-normalize an image-space mask into [0, 1]."""
    if not smoothing_cfg or not smoothing_cfg.get("enabled", False):
        return image_mask
    kernel_size = int(smoothing_cfg.get("blur_kernel_size", 7))
    sigma = float(smoothing_cfg.get("blur_sigma", 2.0))
    kernel = _gaussian_kernel_2d(kernel_size, sigma, image_mask.device, image_mask.dtype)
    padding = kernel_size // 2
    smoothed = F.conv2d(image_mask, kernel, padding=padding)
    min_values = smoothed.amin(dim=(2, 3), keepdim=True)
    max_values = smoothed.amax(dim=(2, 3), keepdim=True)
    denom = (max_values - min_values).clamp_min(1e-8)
    return (smoothed - min_values) / denom


def token_mask_to_image_mask(
    token_mask: torch.Tensor,
    image_size: int,
    patch_size: int,
    smoothing_cfg: dict | None = None,
) -> torch.Tensor:
    """Upsample token mask to image space.

    token_mask shape: [B, N]
    output shape: [B, 1, H, W]
    """
    batch_size, num_tokens = token_mask.shape
    grid = int(math.sqrt(num_tokens))
    if grid * grid != num_tokens:
        raise ValueError(f"Token count {num_tokens} is not a square patch grid")
    mask_grid = token_mask.view(batch_size, 1, grid, grid)
    image_mask = F.interpolate(mask_grid, size=(image_size, image_size), mode="nearest")
    return apply_mask_smoothing(image_mask, smoothing_cfg)
