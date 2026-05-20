"""Token hooks for ViT-style attack backbones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class HookState:
    """Holds the latest hooked token tensor."""

    tokens: Optional[torch.Tensor] = None


def register_token_hook(
    module: torch.nn.Module,
    token_layout: str,
    logger=None,
) -> Tuple[HookState, torch.utils.hooks.RemovableHandle]:
    """Register a pre-forward hook that stores block-input patch-token activations.

    Expected shape:
    - token tensor: [batch, seq_len, dim]
    - or token tensor: [seq_len, batch, dim]
    """

    state = HookState()

    def hook_fn(_module, inputs):
        tokens = inputs[0] if isinstance(inputs, tuple) else inputs
        if tokens.ndim != 3:
            raise ValueError(f"Expected 3D token tensor from hook, got shape {tuple(tokens.shape)}")
        if token_layout == "sbd":
            # open_clip residual blocks emit [seq_len, batch, dim]
            tokens = tokens.permute(1, 0, 2).contiguous()
        elif token_layout != "bsd":
            raise ValueError(f"Unsupported token layout: {token_layout}")
        # Remove CLS token. Result shape: [B, N, C]
        patch_tokens = tokens[:, 1:, :]
        if patch_tokens.requires_grad:
            patch_tokens.retain_grad()
        state.tokens = patch_tokens
        if logger is not None:
            logger.info("Hooked patch tokens shape: %s", tuple(patch_tokens.shape))

    handle = module.register_forward_pre_hook(hook_fn)
    return state, handle
