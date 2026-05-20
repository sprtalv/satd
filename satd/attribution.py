"""Token contribution computation for SATD."""

from __future__ import annotations

import math

import torch


def token_contribution_from_hooked_grad(patch_tokens: torch.Tensor, loss: torch.Tensor) -> torch.Tensor:
    """Compute token contribution c_i = ||grad_{z_i} loss||_2.

    patch_tokens shape: [B, N, C]
    loss shape: scalar or [B]
    output shape: [B, N]
    """
    scalar_loss = loss.mean()
    grads = torch.autograd.grad(
        scalar_loss,
        patch_tokens,
        retain_graph=True,
        create_graph=False,
        allow_unused=False,
    )[0]
    return grads.norm(p=2, dim=-1)


def patch_contribution_from_input_grad(
    input_image: torch.Tensor,
    loss: torch.Tensor,
    patch_size: int,
) -> torch.Tensor:
    """Fallback contribution proxy from input gradients aggregated per patch.

    input_image shape: [B, 3, H, W]
    returns: [B, N]
    """
    grads = torch.autograd.grad(loss.mean(), input_image, retain_graph=True, create_graph=False)[0]
    grad_map = grads.abs().mean(dim=1, keepdim=False)
    batch_size, height, width = grad_map.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Image size {(height, width)} must be divisible by patch_size={patch_size} "
            "for patch-contribution fallback."
        )
    grid_h = height // patch_size
    grid_w = width // patch_size
    patches = grad_map.view(batch_size, grid_h, patch_size, grid_w, patch_size)
    patches = patches.mean(dim=(2, 4))
    return patches.reshape(batch_size, grid_h * grid_w)
