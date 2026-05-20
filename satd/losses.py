"""Attack losses for FOA and proxy settings."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def feature_alignment_loss(source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
    """Compute 1 - cosine similarity between normalized feature tensors."""
    source_features = F.normalize(source_features, dim=-1)
    target_features = F.normalize(target_features, dim=-1)
    cosine = torch.sum(source_features * target_features, dim=-1)
    return 1.0 - cosine
