"""Patch-aligned weak augmentations and token stability estimation."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_blur_rgb(images: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    if kernel_size <= 1:
        return images
    if kernel_size % 2 == 0:
        raise ValueError(f"Gaussian kernel size must be odd, got {kernel_size}")
    coords = torch.arange(kernel_size, device=images.device, dtype=images.dtype) - (kernel_size - 1) / 2.0
    kernel_1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-8)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d / kernel_2d.sum().clamp_min(1e-8)
    kernel = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(images.shape[1], 1, 1, 1)
    return F.conv2d(images, kernel, padding=kernel_size // 2, groups=images.shape[1])


def apply_weak_augmentations(images: torch.Tensor, config: dict, view_index: int) -> torch.Tensor:
    """Apply patch-aligned weak augmentations in tensor space.

    images shape: [B, 3, H, W]
    """
    out = images
    aug_cfg = config.get("augmentations", {})
    if aug_cfg.get("crop", False) or aug_cfg.get("affine", False) or aug_cfg.get("translation", False):
        raise ValueError(
            "SATD stability augmentations must preserve patch alignment: crop/affine/translation are not allowed."
        )

    brightness_strength = float(config.get("brightness", 0.0))
    contrast_strength = float(config.get("contrast", 0.0))
    if aug_cfg.get("brightness", True):
        brightness_delta = ((view_index % 3) - 1) * brightness_strength
        out = torch.clamp(out + brightness_delta, 0.0, 1.0)
    if aug_cfg.get("contrast", True):
        contrast_scale = 1.0 + (((view_index % 4) - 1.5) / 1.5) * contrast_strength
        mean = out.mean(dim=(2, 3), keepdim=True)
        out = torch.clamp((out - mean) * contrast_scale + mean, 0.0, 1.0)

    noise_std = float(config.get("gaussian_noise_std", 0.0))
    if aug_cfg.get("gaussian_noise", True) and noise_std > 0:
        generator = torch.Generator(device=out.device)
        generator.manual_seed(int(config.get("seed", 0)) + int(view_index))
        noise = torch.randn(out.shape, device=out.device, dtype=out.dtype, generator=generator)
        out = torch.clamp(out + noise_std * noise, 0.0, 1.0)
    if aug_cfg.get("blur", False):
        blur_kernel = int(config.get("blur_kernel", 3))
        blur_sigma = float(config.get("blur_sigma", 0.5)) * (1.0 + 0.05 * (view_index % 5))
        out = torch.clamp(_gaussian_blur_rgb(out, blur_kernel, blur_sigma), 0.0, 1.0)
    return out


def normalized_cosine_stability(tokens_a: torch.Tensor, tokens_b: torch.Tensor) -> torch.Tensor:
    """Compute tokenwise cosine stability.

    tokens_* shape: [B, N, C]
    returns: [B, N]
    """
    a = F.normalize(tokens_a, dim=-1)
    b = F.normalize(tokens_b, dim=-1)
    return torch.sum(a * b, dim=-1)
