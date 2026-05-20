"""FOA-aligned SATD attacks with multi-surrogate ensemble support."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from satd.config import load_config, validate_experiment_type
from satd.controls import (
    contribution_distribution_matched_masks,
    contribution_matched_mask,
    contribution_sum_matched_masks,
    count_matched_masks,
    random_split_masks,
    shuffled_stability_scores,
)
from satd.data import load_rgb_image
from satd.io_utils import save_records
from satd.losses import feature_alignment_loss
from satd.masks import minmax_normalize, token_mask_to_image_mask, topk_binary_mask
from satd.models import AttackBackboneBundle, load_surrogate_ensemble
from satd.pairing import build_pairs_from_config
from satd.stability import apply_weak_augmentations, normalized_cosine_stability
from satd.utils import choose_device, ensure_dir, save_yaml, set_seed, setup_logging


def _pil_to_batch(image: Image.Image, preprocess, device: torch.device) -> torch.Tensor:
    return preprocess(image).unsqueeze(0).to(device)


def transforms_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    array = (image_tensor.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype("uint8")
    return Image.fromarray(array)


def _save_image_tensor(image_tensor: torch.Tensor, path: Path) -> None:
    image = image_tensor.detach().cpu().clamp(0.0, 1.0)[0]
    transforms_to_pil(image).save(path)


def _build_backbone_pretrained_audit(
    bundles: list[AttackBackboneBundle],
    pairs_df,
    device: torch.device,
) -> Dict[str, object]:
    records: list[Dict[str, object]] = []
    if len(pairs_df) == 0:
        return {"records": records, "note": "No samples available for feature sanity check."}

    source_a = load_rgb_image(pairs_df.iloc[0]["source_image_path"])
    source_b = load_rgb_image(pairs_df.iloc[min(1, len(pairs_df) - 1)]["source_image_path"])

    for bundle in bundles:
        x_a = _pil_to_batch(source_a, bundle.preprocess_pil, device)
        x_b = _pil_to_batch(source_b, bundle.preprocess_pil, device)
        with torch.no_grad():
            feat_a_1 = bundle.feature_fn(x_a)
            feat_a_2 = bundle.feature_fn(x_a)
            feat_b = bundle.feature_fn(x_b)
        same_img_cos = float(_cosine_similarity(feat_a_1, feat_a_2).mean().item())
        diff_img_cos = float(_cosine_similarity(feat_a_1, feat_b).mean().item())
        norm_a_1 = float(feat_a_1.norm(p=2, dim=-1).mean().item())
        norm_a_2 = float(feat_a_2.norm(p=2, dim=-1).mean().item())
        norm_b = float(feat_b.norm(p=2, dim=-1).mean().item())
        records.append(
            {
                "surrogate_name": bundle.name,
                "loader_type": bundle.backbone_type,
                "pretrained_loaded": bool(bundle.pretrained_loaded),
                "checkpoint_path": bundle.checkpoint_path,
                "pretrained_audit": bundle.pretrained_audit or {},
                "feature_sanity": {
                    "same_image_cosine_aa": same_img_cos,
                    "different_image_cosine_ab": diff_img_cos,
                    "feature_norm_a1": norm_a_1,
                    "feature_norm_a2": norm_a_2,
                    "feature_norm_b": norm_b,
                    "same_image_cosine_near_one": bool(same_img_cos > 0.9999),
                    "different_image_not_degenerate": bool(abs(diff_img_cos) < 0.9999),
                    "norms_stable": bool(abs(norm_a_1 - norm_a_2) < 1e-6),
                },
            }
        )
    return {"records": records}


def _cosine_similarity(features_a: torch.Tensor, features_b: torch.Tensor) -> torch.Tensor:
    return torch.sum(F.normalize(features_a, dim=-1) * F.normalize(features_b, dim=-1), dim=-1)


def _compute_alignment_loss_from_features(image_features: torch.Tensor, target_feature: torch.Tensor) -> torch.Tensor:
    return feature_alignment_loss(image_features, target_feature)


def _cosine_similarity_from_features(image_features: torch.Tensor, target_feature: torch.Tensor) -> torch.Tensor:
    return _cosine_similarity(image_features, target_feature)


def _forward_image_features(bundle: AttackBackboneBundle, image_tensor: torch.Tensor) -> torch.Tensor:
    return bundle.feature_fn(image_tensor)


def _forward_features_and_tokens(bundle: AttackBackboneBundle, image_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if bundle.intermediate_forward_fn is None:
        raise RuntimeError(f"Backbone {bundle.backbone_name} does not provide intermediate tokens.")
    return bundle.intermediate_forward_fn(image_tensor)


def _patch_tokens_from_layer_tokens(bundle: AttackBackboneBundle, layer_tokens: torch.Tensor) -> torch.Tensor:
    num_tokens = layer_tokens.shape[1]
    grid = int(num_tokens**0.5)
    if grid * grid == num_tokens:
        return layer_tokens
    if num_tokens > 1:
        stripped = layer_tokens[:, 1:, :]
        stripped_grid = int(stripped.shape[1] ** 0.5)
        if stripped_grid * stripped_grid == stripped.shape[1]:
            return stripped
    raise ValueError(f"Unsupported token layout for patch-token slicing: backbone={bundle.backbone_type}, shape={tuple(layer_tokens.shape)}")


def _score_map_to_mask(score_map: torch.Tensor, coverage: float) -> torch.Tensor:
    flat = score_map.view(score_map.shape[0], -1)
    mask_flat = topk_binary_mask(flat, coverage)
    return mask_flat.view_as(score_map)


def _topk_threshold(score_map: torch.Tensor, coverage: float) -> torch.Tensor:
    flat = score_map.view(score_map.shape[0], -1)
    numel = flat.shape[1]
    k = max(1, min(numel, int(math.ceil(float(coverage) * numel))))
    topk_values = torch.topk(flat, k=k, dim=1).values
    threshold = topk_values[:, -1]
    return threshold.view(-1, 1, 1, 1)


def _enforce_overlap_policy(stable_mask: torch.Tensor, fragile_mask: torch.Tensor, allow_overlap: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if allow_overlap:
        return stable_mask, fragile_mask
    overlap = (stable_mask > 0) & (fragile_mask > 0)
    fragile_mask = fragile_mask.clone()
    fragile_mask[overlap] = 0.0
    return stable_mask, fragile_mask


def _coverage_preserving_disjoint_masks(
    stable_source: torch.Tensor,
    fragile_source: torch.Tensor,
    stable_coverage: float,
    fragile_coverage: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    stable_mask = _score_map_to_mask(stable_source, stable_coverage)
    stable_bool = stable_mask > 0
    flat_fragile = fragile_source.view(fragile_source.shape[0], -1)
    flat_stable = stable_bool.view(stable_bool.shape[0], -1)
    filtered_fragile = flat_fragile.clone()
    filtered_fragile[flat_stable] = -1e9
    fragile_flat = topk_binary_mask(filtered_fragile, fragile_coverage)
    fragile_mask = fragile_flat.view_as(stable_mask)
    fragile_mask[stable_bool] = 0.0
    return stable_mask, fragile_mask


def _estimate_representation_stability(bundle: AttackBackboneBundle, image_tensor: torch.Tensor, stability_cfg: Dict) -> torch.Tensor:
    views = []
    for view_index in range(stability_cfg["num_views"]):
        augmented = apply_weak_augmentations(image_tensor, stability_cfg, view_index)
        _, layer_tokens = _forward_features_and_tokens(bundle, augmented)
        patch_tokens = _patch_tokens_from_layer_tokens(bundle, layer_tokens)
        views.append(patch_tokens.detach())
    pair_scores = []
    for index_a in range(len(views)):
        for index_b in range(index_a + 1, len(views)):
            pair_scores.append(normalized_cosine_stability(views[index_a], views[index_b]))
    if not pair_scores:
        return torch.ones(views[0].shape[:2], device=image_tensor.device)
    return torch.stack(pair_scores, dim=0).mean(dim=0)


def _estimate_representation_state(bundle: AttackBackboneBundle, image_tensor: torch.Tensor, stability_cfg: Dict) -> Dict[str, torch.Tensor]:
    views = []
    eta = 1e-8
    for view_index in range(stability_cfg["num_views"]):
        augmented = apply_weak_augmentations(image_tensor, stability_cfg, view_index)
        _, layer_tokens = _forward_features_and_tokens(bundle, augmented)
        patch_tokens = _patch_tokens_from_layer_tokens(bundle, layer_tokens)
        views.append(patch_tokens.detach())
    pair_scores = []
    for index_a in range(len(views)):
        for index_b in range(index_a + 1, len(views)):
            pair_scores.append(normalized_cosine_stability(views[index_a], views[index_b]))
    if pair_scores:
        stability_scores = torch.stack(pair_scores, dim=0).mean(dim=0)
    else:
        stability_scores = torch.ones(views[0].shape[:2], device=image_tensor.device)
    normalized_views = [view / (view.norm(p=2, dim=-1, keepdim=True) + eta) for view in views]
    rep_confidence = torch.stack(normalized_views, dim=0).mean(dim=0).norm(p=2, dim=-1)
    return {
        "stability_scores": stability_scores,
        "rep_confidence": rep_confidence,
    }


def _estimate_gradient_consistency(
    bundle: AttackBackboneBundle,
    image_tensor: torch.Tensor,
    target_feature: torch.Tensor,
    stability_cfg: Dict,
) -> Dict:
    grad_views = []
    contribution_views = []
    eta = 1e-8

    for view_index in range(stability_cfg["num_views"]):
        augmented = apply_weak_augmentations(image_tensor, stability_cfg, view_index).clone().detach().requires_grad_(True)
        image_features, layer_tokens = _forward_features_and_tokens(bundle, augmented)
        loss = _compute_alignment_loss_from_features(image_features, target_feature).mean()
        layer_grads = torch.autograd.grad(loss, layer_tokens, retain_graph=False, create_graph=False, allow_unused=True)[0]
        if layer_grads is None:
            raise RuntimeError(f"target-conditioned token gradients are unavailable for surrogate={bundle.name}.")
        patch_grads = _patch_tokens_from_layer_tokens(bundle, layer_grads)
        grad_norms = patch_grads.norm(p=2, dim=-1)
        if not torch.isfinite(grad_norms).all() or grad_norms.max().item() <= 0:
            raise RuntimeError(f"target-conditioned token gradients are invalid or zero for surrogate={bundle.name}.")
        grad_views.append(patch_grads.detach())
        contribution_views.append(grad_norms.detach())

    contribution_scores = torch.stack(contribution_views, dim=0).mean(dim=0)
    normalized_grad_views = [view / (view.norm(p=2, dim=-1, keepdim=True) + eta) for view in grad_views]

    pair_scores = []
    for index_a in range(len(normalized_grad_views)):
        for index_b in range(index_a + 1, len(normalized_grad_views)):
            pair_scores.append(torch.sum(normalized_grad_views[index_a] * normalized_grad_views[index_b], dim=-1))
    if pair_scores:
        stability_scores = torch.stack(pair_scores, dim=0).mean(dim=0)
    else:
        stability_scores = torch.ones_like(contribution_scores)

    return {
        "contribution_scores": contribution_scores,
        "stability_scores": stability_scores,
        "grad_confidence": torch.stack(normalized_grad_views, dim=0).mean(dim=0).norm(p=2, dim=-1),
        "grad_stability_mean": float(stability_scores.mean().item()),
        "grad_stability_std": float(stability_scores.std(unbiased=False).item()),
        "token_grad_valid": True,
    }


def _token_scores_to_image_score_map(bundle: AttackBackboneBundle, token_scores: torch.Tensor, image_size: int) -> torch.Tensor:
    score_map = token_mask_to_image_mask(
        token_scores,
        image_size=image_size,
        patch_size=bundle.patch_size,
        smoothing_cfg=None,
    )
    return minmax_normalize(score_map.view(score_map.shape[0], -1)).view_as(score_map)


def _rank_normalize(token_scores: torch.Tensor) -> torch.Tensor:
    flat = token_scores.view(token_scores.shape[0], -1)
    ranks = torch.argsort(torch.argsort(flat, dim=1), dim=1).to(dtype=token_scores.dtype)
    denom = max(1, flat.shape[1] - 1)
    normalized = ranks / float(denom)
    return normalized.view_as(token_scores)


def _variant_spec(variant_name: str, config: Dict) -> Dict:
    base_update_cfg = config["mask"].get("update", {})
    base_mode = base_update_cfg.get("mode", "static")
    base_period = int(base_update_cfg.get("period", 20))
    defaults = {
        "kind": "v1",
        "use_stable": False,
        "use_fragile": False,
        "use_drop": False,
        "use_cons": False,
        "mask_update_mode": "static",
        "mask_update_period": base_period,
    }
    specs = {
        "global_only": defaults,
        "full_satd_v1": {**defaults, "use_stable": True, "use_fragile": True},
        "random_split": {**defaults, "use_stable": True, "use_fragile": True},
        "count_matched": {**defaults, "use_stable": True, "use_fragile": True},
        "contribution_sum_matched": {**defaults, "use_stable": True, "use_fragile": True},
        "contribution_distribution_matched": {**defaults, "use_stable": True, "use_fragile": True},
        "shuffled_stability": {**defaults, "use_stable": True, "use_fragile": True},
        "contribution_matched": {**defaults, "use_stable": True, "use_fragile": True},
        "satd_v2_full": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
        },
        "satd_v2_no_drop": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": False,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
        },
        "satd_v2_no_cons": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": False,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
        },
        "satd_v2_rep_stability": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "representation_cosine_mean",
        },
        "satd_v2_static": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": "static",
            "mask_update_period": base_period,
        },
        "satd_v2_periodic": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": "periodic",
            "mask_update_period": base_period,
        },
        "satd_no_drop_rep": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": False,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "representation_stability",
            "drop_form": "no_drop",
        },
        "satd_hard_drop_rep_005": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "representation_stability",
            "drop_form": "hard_drop",
            "lambda_d_override": 0.05,
        },
        "satd_margin_drop_rep_005_delta001": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "representation_stability",
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.01,
        },
        "satd_margin_drop_rep_005_delta003": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "representation_stability",
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
        "satd_soft_drop_rep_005_T01": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "representation_stability",
            "drop_form": "soft_drop",
            "lambda_d_override": 0.05,
            "soft_temperature": 0.1,
        },
        "satd_soft_drop_rep_005_T02": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "representation_stability",
            "drop_form": "soft_drop",
            "lambda_d_override": 0.05,
            "soft_temperature": 0.2,
        },
        "satd_margin_rep": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "representation_stability",
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
        "satd_margin_grad": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "gradient_consistency",
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
        "satd_margin_hybrid_linear_alpha025": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "hybrid_linear",
            "hybrid_alpha": 0.25,
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
        "satd_margin_hybrid_linear_alpha05": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "hybrid_linear",
            "hybrid_alpha": 0.5,
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
        "satd_margin_hybrid_linear_alpha075": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "hybrid_linear",
            "hybrid_alpha": 0.75,
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
        "satd_margin_hybrid_rank_alpha05": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "hybrid_rank",
            "hybrid_alpha": 0.5,
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
        "satd_margin_gated_hybrid_alphaMax03": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "gated_hybrid",
            "gated_alpha_max": 0.3,
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
        "satd_margin_gated_hybrid_alphaMax05": {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "stability_override": "gated_hybrid",
            "gated_alpha_max": 0.5,
            "drop_form": "margin_drop",
            "lambda_d_override": 0.05,
            "margin_delta": 0.03,
        },
    }
    drop_scan_aliases = {
        "satd_v2_drop_0": 0.0,
        "satd_v2_drop_005": 0.05,
        "satd_v2_drop_01": 0.1,
        "satd_v2_drop_02": 0.2,
        "satd_v2_drop_03": 0.3,
        "satd_v2_drop_05": 0.5,
    }
    rep_drop_scan_aliases = {
        "satd_v2_rep_drop_0": 0.0,
        "satd_v2_rep_drop_01": 0.1,
        "satd_v2_rep_drop_05": 0.5,
    }
    if variant_name in drop_scan_aliases:
        specs[variant_name] = {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "lambda_d_override": float(drop_scan_aliases[variant_name]),
            "drop_form": "hard_drop",
        }
    if variant_name in rep_drop_scan_aliases:
        specs[variant_name] = {
            "kind": "v2",
            "use_stable": True,
            "use_drop": True,
            "use_cons": True,
            "mask_update_mode": base_mode,
            "mask_update_period": base_period,
            "lambda_d_override": float(rep_drop_scan_aliases[variant_name]),
            "stability_override": "representation_stability",
            "drop_form": "hard_drop",
        }
    if variant_name not in specs:
        raise ValueError(f"Unsupported SATD variant: {variant_name}")
    spec = dict(specs[variant_name])
    if spec.get("stability_override") == "representation_cosine_mean":
        spec["stability_override"] = "representation_stability"
    spec.setdefault("drop_form", "hard_drop" if spec.get("use_drop") else "no_drop")
    spec.setdefault("margin_delta", float(config.get("satd_raw", {}).get("margin_delta", 0.0)))
    spec.setdefault("soft_temperature", float(config.get("satd_raw", {}).get("soft_temperature", 0.1)))
    spec.setdefault("soft_tau_source", str(config.get("satd_raw", {}).get("soft_tau_source", "quantile")))
    spec.setdefault("soft_tau_f_override", config.get("satd_raw", {}).get("soft_tau_f"))
    spec.setdefault("hybrid_alpha", config.get("satd_raw", {}).get("hybrid_alpha"))
    spec.setdefault("gated_alpha_max", float(config.get("satd_raw", {}).get("gated_hybrid", {}).get("alpha_max", 0.3)))
    spec.setdefault("gated_normalize_mode", str(config.get("satd_raw", {}).get("gated_hybrid", {}).get("normalize_mode", "minmax")))
    return spec


def _should_refresh_masks(step: int, mode: str, period: int, current_masks: Dict | None) -> bool:
    if mode == "static":
        return current_masks is None and step == 0
    if mode == "periodic":
        return step == 0 or (step > 0 and step % max(1, period) == 0)
    if mode == "dynamic":
        return True
    raise ValueError(f"Unsupported mask update mode: {mode}")


def _normalize_weights(weights: torch.Tensor, min_weight: float | None = None, max_weight: float | None = None) -> torch.Tensor:
    normalized = weights / weights.sum().clamp_min(1e-8)
    if min_weight is not None or max_weight is not None:
        min_weight = 0.0 if min_weight is None else min_weight
        max_weight = 1.0 if max_weight is None else max_weight
        normalized = normalized.clamp(min=min_weight, max=max_weight)
        normalized = normalized / normalized.sum().clamp_min(1e-8)
    return normalized


def _compute_ensemble_weights(config: Dict, bundles: list[AttackBackboneBundle]) -> torch.Tensor:
    ensemble_mode = config.get("ensemble", {}).get("mode", "mean")
    if ensemble_mode == "fixed":
        init_weights = torch.tensor(
            [float(config.get("surrogate_init_weights", {}).get(bundle.name, 1.0)) for bundle in bundles],
            dtype=torch.float32,
        )
    else:
        init_weights = torch.ones(len(bundles), dtype=torch.float32)
    return _normalize_weights(init_weights)


def _save_surrogate_weight_status(output_dir: Path, diagnostics: list[Dict[str, object]]) -> None:
    path = output_dir / "surrogate_weight_status.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2, ensure_ascii=False)


def _weighted_image_space_mean(maps: list[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
    stacked = torch.stack(maps, dim=0)
    weight_view = weights.view(-1, 1, 1, 1, 1).to(stacked.device, stacked.dtype)
    return (stacked * weight_view).sum(dim=0)


def _augment_control_diagnostics(
    diagnostics: list[Dict],
    variant_name: str,
    stable_mask: torch.Tensor,
    fragile_mask: torch.Tensor,
    satd_stable_mask: torch.Tensor,
    satd_fragile_mask: torch.Tensor,
    contribution_map: torch.Tensor,
) -> list[Dict]:
    contrib_flat = contribution_map.view(-1)
    stable_flat = stable_mask.view(-1)
    fragile_flat = fragile_mask.view(-1)
    satd_stable_flat = satd_stable_mask.view(-1)
    satd_fragile_flat = satd_fragile_mask.view(-1)
    bins = torch.linspace(0.0, 1.0, steps=11, device=contrib_flat.device, dtype=contrib_flat.dtype)

    def _hist(mask: torch.Tensor) -> torch.Tensor:
        selected = contrib_flat[mask > 0]
        if selected.numel() == 0:
            return torch.zeros(10, device=contrib_flat.device, dtype=contrib_flat.dtype)
        hist = torch.histc(selected, bins=10, min=0.0, max=1.0)
        return hist / hist.sum().clamp_min(1e-8)

    stable_count = int((stable_flat > 0).sum().item())
    fragile_count = int((fragile_flat > 0).sum().item())
    satd_stable_count = int((satd_stable_flat > 0).sum().item())
    satd_fragile_count = int((satd_fragile_flat > 0).sum().item())
    stable_sum = float(torch.sum(contrib_flat * stable_flat).item())
    fragile_sum = float(torch.sum(contrib_flat * fragile_flat).item())
    satd_stable_sum = float(torch.sum(contrib_flat * satd_stable_flat).item())
    satd_fragile_sum = float(torch.sum(contrib_flat * satd_fragile_flat).item())
    total_sum = stable_sum + fragile_sum
    satd_total_sum = satd_stable_sum + satd_fragile_sum
    stable_rel_error = abs(stable_sum - satd_stable_sum) / max(abs(satd_stable_sum), 1e-8)
    fragile_rel_error = abs(fragile_sum - satd_fragile_sum) / max(abs(satd_fragile_sum), 1e-8)
    total_rel_error = abs(total_sum - satd_total_sum) / max(abs(satd_total_sum), 1e-8)
    hist_l1 = float(0.5 * ((_hist(stable_flat) - _hist(satd_stable_flat)).abs().sum() + (_hist(fragile_flat) - _hist(satd_fragile_flat)).abs().sum()).item())
    overlap_ratio = float((((stable_mask > 0) & (fragile_mask > 0)).float().mean().item()))
    stable_intersection = float(((stable_flat > 0) & (satd_stable_flat > 0)).sum().item())
    fragile_intersection = float(((fragile_flat > 0) & (satd_fragile_flat > 0)).sum().item())
    ctrl_all_flat = ((stable_flat > 0) | (fragile_flat > 0)).float()
    satd_all_flat = ((satd_stable_flat > 0) | (satd_fragile_flat > 0)).float()
    all_intersection = float(((ctrl_all_flat > 0) & (satd_all_flat > 0)).sum().item())
    stable_union = float(((stable_flat > 0) | (satd_stable_flat > 0)).sum().item())
    fragile_union = float(((fragile_flat > 0) | (satd_fragile_flat > 0)).sum().item())
    all_union = float(((ctrl_all_flat > 0) | (satd_all_flat > 0)).sum().item())
    jaccard_stable = stable_intersection / max(1.0, stable_union)
    jaccard_fragile = fragile_intersection / max(1.0, fragile_union)
    jaccard_all = all_intersection / max(1.0, all_union)
    same_stable = bool(torch.equal((stable_flat > 0), (satd_stable_flat > 0)))
    same_fragile = bool(torch.equal((fragile_flat > 0), (satd_fragile_flat > 0)))
    same_all = bool(torch.equal((ctrl_all_flat > 0), (satd_all_flat > 0)))
    matching_failure = bool(
        overlap_ratio > 0.0
        or stable_count != satd_stable_count
        or fragile_count != satd_fragile_count
        or (variant_name in {"contribution_sum_matched", "contribution_distribution_matched"} and total_rel_error > 0.10)
    )
    if matching_failure and variant_name in {"count_matched", "contribution_sum_matched", "contribution_distribution_matched"}:
        logger = logging.getLogger(__name__)
        logger.warning(
            "%s diagnostics failure: total_rel_error=%.6f stable_count=%d/%d fragile_count=%d/%d",
            variant_name,
            total_rel_error,
            stable_count,
            satd_stable_count,
            fragile_count,
            satd_fragile_count,
        )
    for item in diagnostics:
        item.setdefault("variant", variant_name)
        item.setdefault("candidate_pool_size", int(contrib_flat.numel()))
        item["stable_count"] = stable_count
        item["fragile_count"] = fragile_count
        item["selected_stable_count"] = stable_count
        item["selected_fragile_count"] = fragile_count
        item["satd_stable_count"] = satd_stable_count
        item["satd_fragile_count"] = satd_fragile_count
        item["stable_contribution_sum"] = stable_sum
        item["fragile_contribution_sum"] = fragile_sum
        item["satd_stable_contribution_sum"] = satd_stable_sum
        item["satd_fragile_contribution_sum"] = satd_fragile_sum
        item["stable_contribution_rel_error"] = stable_rel_error
        item["fragile_contribution_rel_error"] = fragile_rel_error
        item["total_contribution_rel_error"] = total_rel_error
        item.setdefault("stable_hist_l1", hist_l1)
        item.setdefault("fragile_hist_l1", hist_l1)
        item["contribution_hist_l1"] = hist_l1
        item["matching_failure"] = matching_failure
        item["stable_fragile_overlap_ratio"] = overlap_ratio
        item["jaccard_ctrl_stable_vs_satd_stable"] = jaccard_stable
        item["jaccard_ctrl_fragile_vs_satd_fragile"] = jaccard_fragile
        item["jaccard_ctrl_all_vs_satd_all"] = jaccard_all
        item["overlap_ctrl_stable_with_satd_stable"] = stable_intersection / max(1.0, float((satd_stable_flat > 0).sum().item()))
        item["overlap_ctrl_fragile_with_satd_fragile"] = fragile_intersection / max(1.0, float((satd_fragile_flat > 0).sum().item()))
        item["overlap_ctrl_all_with_satd_all"] = all_intersection / max(1.0, float((satd_all_flat > 0).sum().item()))
        item["same_stable_mask_as_satd"] = same_stable
        item["same_fragile_mask_as_satd"] = same_fragile
        item["same_all_mask_as_satd"] = same_all
        if not item.get("matching_failure_reason"):
            reasons = []
            if overlap_ratio > 0.0:
                reasons.append("overlap")
            if stable_count != satd_stable_count:
                reasons.append("stable_count_mismatch")
            if fragile_count != satd_fragile_count:
                reasons.append("fragile_count_mismatch")
            if variant_name in {"contribution_sum_matched", "contribution_distribution_matched"} and total_rel_error > 0.10:
                reasons.append("total_rel_error>0.10")
            item["matching_failure_reason"] = "|".join(reasons)
        item.setdefault("num_random_trials_used", 0)
        item.setdefault("num_swap_iters_used", 0)
        item.setdefault("final_matching_objective", float(total_rel_error + hist_l1))
    return diagnostics


def _build_masks_from_score_maps(score_state: Dict, config: Dict, variant_name: str) -> tuple[Dict[str, torch.Tensor | None], list[Dict]]:
    mask_cfg = config["mask"]
    satd_cfg = config.get("satd_raw", {})
    allow_overlap = bool(satd_cfg.get("allow_stable_fragile_overlap", True))
    disjoint_strategy = str(satd_cfg.get("disjoint_strategy", "remove_overlap"))
    num_random_trials = int(mask_cfg.get("contribution_matched", {}).get("num_random_trials", 128))
    spec = _variant_spec(variant_name, config)

    if spec["kind"] == "v2":
        stable_source = score_state["ensemble_v2_stable_map"]
        fragile_source = score_state["ensemble_v2_fragile_map"]
        if spec.get("stability_override") in {"representation_cosine_mean", "representation_stability"}:
            stable_source = score_state["ensemble_v2_rep_stable_map"]
            fragile_source = score_state["ensemble_v2_rep_fragile_map"]
        elif spec.get("stability_override") == "hybrid_linear":
            stable_source = score_state["ensemble_v2_hybrid_linear_stable_map"]
            fragile_source = score_state["ensemble_v2_hybrid_linear_fragile_map"]
        elif spec.get("stability_override") == "hybrid_rank":
            stable_source = score_state["ensemble_v2_hybrid_rank_stable_map"]
            fragile_source = score_state["ensemble_v2_hybrid_rank_fragile_map"]
        elif spec.get("stability_override") == "gated_hybrid":
            stable_source = score_state["ensemble_v2_gated_hybrid_stable_map"]
            fragile_source = score_state["ensemble_v2_gated_hybrid_fragile_map"]
    else:
        stable_source = score_state["ensemble_v1_stable_map"]
        fragile_source = score_state["ensemble_v1_fragile_map"]

    stable_mask_pre_overlap = _score_map_to_mask(stable_source, mask_cfg["stable_coverage"])
    fragile_mask_pre_overlap = _score_map_to_mask(fragile_source, mask_cfg["fragile_coverage"])
    if allow_overlap:
        stable_mask, fragile_mask = stable_mask_pre_overlap, fragile_mask_pre_overlap
    elif disjoint_strategy == "coverage_preserving":
        stable_mask, fragile_mask = _coverage_preserving_disjoint_masks(
            stable_source=stable_source,
            fragile_source=fragile_source,
            stable_coverage=float(mask_cfg["stable_coverage"]),
            fragile_coverage=float(mask_cfg["fragile_coverage"]),
        )
    else:
        stable_mask, fragile_mask = _enforce_overlap_policy(stable_mask_pre_overlap, fragile_mask_pre_overlap, allow_overlap)
    satd_stable_mask = stable_mask.clone()
    satd_fragile_mask = fragile_mask.clone()

    stable_cov = float(stable_mask.mean().item())
    fragile_cov = float(fragile_mask.mean().item())
    stable_token_cov = float(stable_mask.mean().item())
    fragile_token_cov = float(fragile_mask.mean().item())
    stable_image_mean = float(stable_mask.mean().item())
    fragile_image_mean = float(fragile_mask.mean().item())
    stable_image_nonzero = float((stable_mask > 0).float().mean().item())
    fragile_image_nonzero = float((fragile_mask > 0).float().mean().item())
    diagnostics = [
        {
            "mask_name": "stable",
            "stable_mask_coverage": stable_cov,
            "fragile_mask_coverage": fragile_cov,
            "stable_token_coverage": stable_token_cov,
            "fragile_token_coverage": fragile_token_cov,
            "stable_image_mask_mean": stable_image_mean,
            "fragile_image_mask_mean": fragile_image_mean,
            "stable_image_mask_nonzero_ratio": stable_image_nonzero,
            "fragile_image_mask_nonzero_ratio": fragile_image_nonzero,
            "disjoint_strategy": disjoint_strategy,
        },
        {
            "mask_name": "fragile",
            "stable_mask_coverage": stable_cov,
            "fragile_mask_coverage": fragile_cov,
            "stable_token_coverage": stable_token_cov,
            "fragile_token_coverage": fragile_token_cov,
            "stable_image_mask_mean": stable_image_mean,
            "fragile_image_mask_mean": fragile_image_mean,
            "stable_image_mask_nonzero_ratio": stable_image_nonzero,
            "fragile_image_mask_nonzero_ratio": fragile_image_nonzero,
            "disjoint_strategy": disjoint_strategy,
        },
    ]

    if variant_name == "random_split":
        random_stable, random_fragile = random_split_masks(stable_mask.view(1, -1), fragile_mask.view(1, -1))
        stable_mask = random_stable.view_as(stable_mask)
        fragile_mask = random_fragile.view_as(fragile_mask)
    elif variant_name == "count_matched":
        stable_mask, fragile_mask, diagnostics = count_matched_masks(
            stable_mask.view(1, -1),
            fragile_mask.view(1, -1),
            variant=variant_name,
        )
        stable_mask = stable_mask.view_as(stable_source)
        fragile_mask = fragile_mask.view_as(fragile_source)
    elif variant_name == "contribution_sum_matched":
        contrib_flat = score_state["ensemble_v2_contribution"].view(1, -1)
        stable_mask, fragile_mask, diagnostics = contribution_sum_matched_masks(
            contribution_scores=contrib_flat,
            satd_stable_mask=stable_mask.view(1, -1),
            satd_fragile_mask=fragile_mask.view(1, -1),
            num_random_trials=num_random_trials,
            variant=variant_name,
        )
        stable_mask = stable_mask.view_as(stable_source)
        fragile_mask = fragile_mask.view_as(fragile_source)
    elif variant_name == "contribution_distribution_matched":
        contrib_flat = score_state["ensemble_v2_contribution"].view(1, -1)
        stable_mask, fragile_mask, diagnostics = contribution_distribution_matched_masks(
            contribution_scores=contrib_flat,
            satd_stable_mask=stable_mask.view(1, -1),
            satd_fragile_mask=fragile_mask.view(1, -1),
            num_random_trials=num_random_trials,
            variant=variant_name,
        )
        stable_mask = stable_mask.view_as(stable_source)
        fragile_mask = fragile_mask.view_as(fragile_source)
    elif variant_name == "shuffled_stability":
        shuffled = shuffled_stability_scores(score_state["ensemble_v1_stability"].view(1, -1)).view_as(score_state["ensemble_v1_stability"])
        shuffled_stable = minmax_normalize(score_state["ensemble_v1_contribution"].view(1, -1)).view_as(score_state["ensemble_v1_contribution"]) * minmax_normalize(shuffled.view(1, -1)).view_as(shuffled)
        shuffled_fragile = minmax_normalize(score_state["ensemble_v1_contribution"].view(1, -1)).view_as(score_state["ensemble_v1_contribution"]) * (1.0 - minmax_normalize(shuffled.view(1, -1)).view_as(shuffled))
        stable_mask = _score_map_to_mask(shuffled_stable, mask_cfg["stable_coverage"])
        fragile_mask = _score_map_to_mask(shuffled_fragile, mask_cfg["fragile_coverage"])
        stable_mask, fragile_mask = _enforce_overlap_policy(stable_mask, fragile_mask, allow_overlap)
    elif variant_name == "contribution_matched":
        stable_flat_ref = stable_mask.view(1, -1)
        fragile_flat_ref = fragile_mask.view(1, -1)
        contrib_flat = score_state["ensemble_v2_contribution"].view(1, -1)
        stable_flat, diag_stable = contribution_matched_mask(contrib_flat, stable_flat_ref, mask_cfg["stable_coverage"], num_random_trials=num_random_trials)
        fragile_flat, diag_fragile = contribution_matched_mask(contrib_flat, fragile_flat_ref, mask_cfg["fragile_coverage"], num_random_trials=num_random_trials)
        stable_mask = stable_flat.view_as(stable_mask)
        fragile_mask = fragile_flat.view_as(fragile_mask)
        diagnostics = [{"mask_name": "stable", **diag_stable}, {"mask_name": "fragile", **diag_fragile}]

    # Always provide explicit coverage semantics from final masks; if diagnostics
    # came from contribution-matched payload, we append coverage fields.
    stable_cov_final = float(stable_mask.mean().item())
    fragile_cov_final = float(fragile_mask.mean().item())
    stable_token_cov_final = float(stable_mask.mean().item())
    fragile_token_cov_final = float(fragile_mask.mean().item())
    stable_image_mean_final = float(stable_mask.mean().item())
    fragile_image_mean_final = float(fragile_mask.mean().item())
    stable_image_nonzero_final = float((stable_mask > 0).float().mean().item())
    fragile_image_nonzero_final = float((fragile_mask > 0).float().mean().item())
    for item in diagnostics:
        item["stable_mask_coverage"] = stable_cov_final
        item["fragile_mask_coverage"] = fragile_cov_final
        item["stable_token_coverage"] = stable_token_cov_final
        item["fragile_token_coverage"] = fragile_token_cov_final
        item["stable_image_mask_mean"] = stable_image_mean_final
        item["fragile_image_mask_mean"] = fragile_image_mean_final
        item["stable_image_mask_nonzero_ratio"] = stable_image_nonzero_final
        item["fragile_image_mask_nonzero_ratio"] = fragile_image_nonzero_final
        item["disjoint_strategy"] = disjoint_strategy
    diagnostics = _augment_control_diagnostics(
        diagnostics=diagnostics,
        variant_name=variant_name,
        stable_mask=stable_mask,
        fragile_mask=fragile_mask,
        satd_stable_mask=satd_stable_mask,
        satd_fragile_mask=satd_fragile_mask,
        contribution_map=score_state["ensemble_v2_contribution"],
    )

    soft_tau_f = spec.get("soft_tau_f_override")
    if soft_tau_f is None:
        soft_tau = _topk_threshold(fragile_source, float(mask_cfg["fragile_coverage"]))
    else:
        soft_tau = torch.full_like(fragile_source, float(soft_tau_f))
    return {
        "stable": stable_mask,
        "fragile": fragile_mask,
        "fragile_score": fragile_source,
        "soft_tau_f": soft_tau,
        "soft_temperature": float(spec.get("soft_temperature", 0.1)),
    }, diagnostics


def _is_mask_based_variant(variant_name: str) -> bool:
    return variant_name in {
        "satd_v2_full",
        "satd_v2_no_drop",
        "satd_v2_no_cons",
        "satd_v2_rep_stability",
        "satd_v2_static",
        "satd_v2_periodic",
        "full_satd_v1",
        "random_split",
        "count_matched",
        "contribution_sum_matched",
        "contribution_distribution_matched",
        "shuffled_stability",
        "contribution_matched",
        "satd_v2_drop_0",
        "satd_v2_drop_005",
        "satd_v2_drop_01",
        "satd_v2_drop_02",
        "satd_v2_drop_03",
        "satd_v2_drop_05",
        "satd_v2_rep_drop_0",
        "satd_v2_rep_drop_01",
        "satd_v2_rep_drop_05",
        "satd_no_drop_rep",
        "satd_hard_drop_rep_005",
        "satd_margin_drop_rep_005_delta001",
        "satd_margin_drop_rep_005_delta003",
        "satd_soft_drop_rep_005_T01",
        "satd_soft_drop_rep_005_T02",
        "satd_margin_rep",
        "satd_margin_grad",
        "satd_margin_hybrid_linear_alpha025",
        "satd_margin_hybrid_linear_alpha05",
        "satd_margin_hybrid_linear_alpha075",
        "satd_margin_hybrid_rank_alpha05",
        "satd_margin_gated_hybrid_alphaMax03",
        "satd_margin_gated_hybrid_alphaMax05",
    }


def _compute_soft_fragile_mask(masks: Dict[str, torch.Tensor | None], device: torch.device) -> torch.Tensor | None:
    fragile_score = masks.get("fragile_score")
    soft_tau_f = masks.get("soft_tau_f")
    if fragile_score is None or soft_tau_f is None:
        return None
    temperature = float(masks.get("soft_temperature", 0.1))
    temperature = max(temperature, 1e-6)
    score = fragile_score.to(device)
    tau = soft_tau_f.to(device)
    return torch.sigmoid((score - tau) / temperature)


def _compute_drop_metrics(
    bundles: list[AttackBackboneBundle],
    adv: torch.Tensor,
    prepared: Dict[str, Dict[str, torch.Tensor]],
    masks: Dict[str, torch.Tensor | None],
    variant_name: str,
    config: Dict,
    ensemble_weights: torch.Tensor,
) -> Dict[str, float]:
    spec = _variant_spec(variant_name, config)
    stable_mask = masks.get("stable")
    fragile_mask = masks.get("fragile")
    soft_fragile_mask = _compute_soft_fragile_mask(masks, adv.device)
    sim_adv_values = []
    sim_drop_values = []
    drop_loss_values = []
    stable_retention_values = []
    fragile_removed_values = []

    with torch.no_grad():
        for bundle in bundles:
            target_feature = prepared[bundle.name]["target_feature"]
            source_tensor = prepared[bundle.name]["source_tensor"]
            adv_feature = _forward_image_features(bundle, adv)
            sim_adv = _cosine_similarity_from_features(adv_feature, target_feature).mean()

            sim_drop = sim_adv
            drop_loss_value = torch.tensor(0.0, device=adv.device)
            stable_retention = sim_adv
            fragile_removed = sim_adv

            if stable_mask is not None:
                x_adv_sta = stable_mask.to(adv.device) * adv + (1.0 - stable_mask.to(adv.device)) * source_tensor
                stable_retention = _cosine_similarity_from_features(_forward_image_features(bundle, x_adv_sta), target_feature).mean()

            if spec.get("drop_form") == "soft_drop" and soft_fragile_mask is not None:
                mask_for_drop = soft_fragile_mask
                x_adv_drop = (1.0 - mask_for_drop) * adv + mask_for_drop * source_tensor
                fragile_removed = _cosine_similarity_from_features(_forward_image_features(bundle, x_adv_drop), target_feature).mean()
                sim_drop = fragile_removed
                drop_loss_value = 1.0 - sim_drop
            elif fragile_mask is not None:
                mask_for_drop = fragile_mask.to(adv.device)
                x_adv_drop = (1.0 - mask_for_drop) * adv + mask_for_drop * source_tensor
                fragile_removed = _cosine_similarity_from_features(_forward_image_features(bundle, x_adv_drop), target_feature).mean()
                sim_drop = fragile_removed
                if spec.get("drop_form") == "margin_drop":
                    margin_delta = float(spec.get("margin_delta", 0.0))
                    drop_loss_value = torch.relu(sim_adv - sim_drop - margin_delta)
                elif spec.get("drop_form") == "hard_drop":
                    drop_loss_value = 1.0 - sim_drop

            sim_adv_values.append(sim_adv)
            sim_drop_values.append(sim_drop)
            drop_loss_values.append(drop_loss_value)
            stable_retention_values.append(stable_retention)
            fragile_removed_values.append(fragile_removed)

    weights = ensemble_weights.to(adv.device)

    def _weighted_mean(values: list[torch.Tensor]) -> float:
        stacked = torch.stack(values, dim=0)
        return float(torch.sum(weights * stacked).item())

    metrics = {
        "sim_adv_target": _weighted_mean(sim_adv_values),
        "sim_drop_target": _weighted_mean(sim_drop_values),
        "drop_loss_value": _weighted_mean(drop_loss_values),
        "stable_retention_sim": _weighted_mean(stable_retention_values),
        "fragile_removed_sim": _weighted_mean(fragile_removed_values),
    }
    metrics["drop_dependency_gap"] = metrics["sim_adv_target"] - metrics["sim_drop_target"]

    if soft_fragile_mask is not None:
        metrics["soft_fra_mask_mean"] = float(soft_fragile_mask.mean().item())
        metrics["soft_fra_mask_min"] = float(soft_fragile_mask.min().item())
        metrics["soft_fra_mask_max"] = float(soft_fragile_mask.max().item())
        metrics["soft_fra_mask_nonzero_ratio"] = float((soft_fragile_mask > 0).float().mean().item())
    else:
        metrics["soft_fra_mask_mean"] = 0.0
        metrics["soft_fra_mask_min"] = 0.0
        metrics["soft_fra_mask_max"] = 0.0
        metrics["soft_fra_mask_nonzero_ratio"] = 0.0

    return metrics


def _prepare_targets_and_sources(
    bundles: list[AttackBackboneBundle],
    source_image: Image.Image,
    target_image: Image.Image,
    device: torch.device,
) -> Dict[str, Dict[str, torch.Tensor]]:
    prepared: Dict[str, Dict[str, torch.Tensor]] = {}
    for bundle in bundles:
        source_tensor = _pil_to_batch(source_image, bundle.preprocess_pil, device)
        target_tensor = _pil_to_batch(target_image, bundle.preprocess_pil, device)
        with torch.no_grad():
            source_feature = _forward_image_features(bundle, source_tensor)
            target_feature = _forward_image_features(bundle, target_tensor)
        prepared[bundle.name] = {
            "source_tensor": source_tensor,
            "target_tensor": target_tensor,
            "source_feature": source_feature,
            "target_feature": target_feature,
        }
    return prepared


def _surrogate_name_to_bundle(bundles: list[AttackBackboneBundle]) -> Dict[str, AttackBackboneBundle]:
    return {bundle.name: bundle for bundle in bundles}


def _compute_per_surrogate_score_state(
    bundles: list[AttackBackboneBundle],
    adv_by_surrogate: Dict[str, torch.Tensor],
    prepared: Dict[str, Dict[str, torch.Tensor]],
    config: Dict,
    variant_name: str,
) -> Dict:
    image_size = int(config["attack_backbone"]["input_size"])
    spec = _variant_spec(variant_name, config)
    hybrid_alpha_cfg = float(spec.get("hybrid_alpha", config.get("satd_raw", {}).get("hybrid_alpha", 0.5)) or 0.5)
    gated_alpha_max_cfg = float(spec.get("gated_alpha_max", config.get("satd_raw", {}).get("gated_hybrid", {}).get("alpha_max", 0.3)))
    gated_normalize_mode = str(spec.get("gated_normalize_mode", config.get("satd_raw", {}).get("gated_hybrid", {}).get("normalize_mode", "minmax")))
    per_surrogate = []
    for bundle in bundles:
        adv = adv_by_surrogate[bundle.name]
        target_feature = prepared[bundle.name]["target_feature"]

        base_input = adv.clone().detach().requires_grad_(True)
        image_features, layer_tokens = _forward_features_and_tokens(bundle, base_input)
        base_loss = _compute_alignment_loss_from_features(image_features, target_feature).mean()
        layer_grads = torch.autograd.grad(base_loss, layer_tokens, retain_graph=False, allow_unused=True)[0]
        if layer_grads is None:
            raise RuntimeError(f"Token gradients are unavailable for surrogate={bundle.name}.")
        v1_contribution = _patch_tokens_from_layer_tokens(bundle, layer_grads).norm(p=2, dim=-1).detach()
        rep_state = _estimate_representation_state(bundle, adv.detach(), config["stability"])
        v1_stability = rep_state["stability_scores"].detach()
        q_rep = rep_state["rep_confidence"].detach()
        v2_state = _estimate_gradient_consistency(bundle, adv.detach(), target_feature, config["stability"])
        v2_contribution = v2_state["contribution_scores"].detach()
        v2_stability = v2_state["stability_scores"].detach()
        q_grad = v2_state["grad_confidence"].detach()

        v1_stable_token = minmax_normalize(v1_contribution) * minmax_normalize(v1_stability)
        v1_fragile_token = minmax_normalize(v1_contribution) * (1.0 - minmax_normalize(v1_stability))
        v2_stable_token = minmax_normalize(v2_contribution) * minmax_normalize(v2_stability)
        v2_fragile_token = minmax_normalize(v2_contribution) * (1.0 - minmax_normalize(v2_stability))
        v2_rep_stable_token = minmax_normalize(v2_contribution) * minmax_normalize(v1_stability)
        v2_rep_fragile_token = minmax_normalize(v2_contribution) * (1.0 - minmax_normalize(v1_stability))
        grad_norm = minmax_normalize(v2_stability)
        rep_norm = minmax_normalize(v1_stability)
        hybrid_linear = hybrid_alpha_cfg * grad_norm + (1.0 - hybrid_alpha_cfg) * rep_norm
        hybrid_rank = hybrid_alpha_cfg * _rank_normalize(v2_stability) + (1.0 - hybrid_alpha_cfg) * _rank_normalize(v1_stability)
        if gated_normalize_mode == "ranknorm":
            gated_rep = _rank_normalize(v1_stability)
            gated_grad = _rank_normalize(v2_stability)
        else:
            gated_rep = minmax_normalize(v1_stability)
            gated_grad = minmax_normalize(v2_stability)
        alpha_gate = gated_alpha_max_cfg * q_grad / (q_grad + q_rep + 1e-8)
        gated_hybrid = (1.0 - alpha_gate) * gated_rep + alpha_gate * gated_grad
        v2_hybrid_linear_stable_token = minmax_normalize(v2_contribution) * minmax_normalize(hybrid_linear)
        v2_hybrid_linear_fragile_token = minmax_normalize(v2_contribution) * (1.0 - minmax_normalize(hybrid_linear))
        v2_hybrid_rank_stable_token = minmax_normalize(v2_contribution) * minmax_normalize(hybrid_rank)
        v2_hybrid_rank_fragile_token = minmax_normalize(v2_contribution) * (1.0 - minmax_normalize(hybrid_rank))
        v2_gated_hybrid_stable_token = minmax_normalize(v2_contribution) * minmax_normalize(gated_hybrid)
        v2_gated_hybrid_fragile_token = minmax_normalize(v2_contribution) * (1.0 - minmax_normalize(gated_hybrid))

        per_surrogate.append(
            {
                "bundle": bundle,
                "name": bundle.name,
                "patch_grid": int(math.sqrt(v2_contribution.shape[1])),
                "feature_shape": list(image_features.shape),
                "token_shape": list(v2_contribution.shape) + [int(layer_tokens.shape[-1])],
                "v1_contribution": v1_contribution,
                "v1_stability": v1_stability,
                "v2_contribution": v2_contribution,
                "v2_stability": v2_stability,
                "rep_stability_mean": float(v1_stability.mean().item()),
                "rep_stability_std": float(v1_stability.std(unbiased=False).item()),
                "grad_stability_mean": v2_state["grad_stability_mean"],
                "grad_stability_std": v2_state["grad_stability_std"],
                "hybrid_linear_stability": hybrid_linear,
                "hybrid_linear_stability_mean": float(hybrid_linear.mean().item()),
                "hybrid_linear_stability_std": float(hybrid_linear.std(unbiased=False).item()),
                "hybrid_rank_stability": hybrid_rank,
                "hybrid_rank_stability_mean": float(hybrid_rank.mean().item()),
                "hybrid_rank_stability_std": float(hybrid_rank.std(unbiased=False).item()),
                "gated_alpha": alpha_gate,
                "gated_alpha_mean": float(alpha_gate.mean().item()),
                "gated_alpha_std": float(alpha_gate.std(unbiased=False).item()),
                "gated_alpha_min": float(alpha_gate.min().item()),
                "gated_alpha_max_observed": float(alpha_gate.max().item()),
                "gated_hybrid_stability": gated_hybrid,
                "gated_hybrid_stability_mean": float(gated_hybrid.mean().item()),
                "gated_hybrid_stability_std": float(gated_hybrid.std(unbiased=False).item()),
                "token_grad_valid": bool(v2_state["token_grad_valid"]),
                "v1_stable_map": _token_scores_to_image_score_map(bundle, v1_stable_token, image_size),
                "v1_fragile_map": _token_scores_to_image_score_map(bundle, v1_fragile_token, image_size),
                "v2_stable_map": _token_scores_to_image_score_map(bundle, v2_stable_token, image_size),
                "v2_fragile_map": _token_scores_to_image_score_map(bundle, v2_fragile_token, image_size),
                "v2_rep_stable_map": _token_scores_to_image_score_map(bundle, v2_rep_stable_token, image_size),
                "v2_rep_fragile_map": _token_scores_to_image_score_map(bundle, v2_rep_fragile_token, image_size),
                "v2_hybrid_linear_stable_map": _token_scores_to_image_score_map(bundle, v2_hybrid_linear_stable_token, image_size),
                "v2_hybrid_linear_fragile_map": _token_scores_to_image_score_map(bundle, v2_hybrid_linear_fragile_token, image_size),
                "v2_hybrid_rank_stable_map": _token_scores_to_image_score_map(bundle, v2_hybrid_rank_stable_token, image_size),
                "v2_hybrid_rank_fragile_map": _token_scores_to_image_score_map(bundle, v2_hybrid_rank_fragile_token, image_size),
                "v2_gated_hybrid_stable_map": _token_scores_to_image_score_map(bundle, v2_gated_hybrid_stable_token, image_size),
                "v2_gated_hybrid_fragile_map": _token_scores_to_image_score_map(bundle, v2_gated_hybrid_fragile_token, image_size),
            }
        )

    return {"per_surrogate": per_surrogate}


def _aggregate_score_state(
    per_surrogate_state: Dict,
    weights: torch.Tensor,
    config: Dict,
) -> Dict:
    entries = per_surrogate_state["per_surrogate"]
    aggregated = {
        "per_surrogate": entries,
        "ensemble_v1_stable_map": _weighted_image_space_mean([entry["v1_stable_map"] for entry in entries], weights),
        "ensemble_v1_fragile_map": _weighted_image_space_mean([entry["v1_fragile_map"] for entry in entries], weights),
        "ensemble_v2_stable_map": _weighted_image_space_mean([entry["v2_stable_map"] for entry in entries], weights),
        "ensemble_v2_fragile_map": _weighted_image_space_mean([entry["v2_fragile_map"] for entry in entries], weights),
        "ensemble_v2_rep_stable_map": _weighted_image_space_mean([entry["v2_rep_stable_map"] for entry in entries], weights),
        "ensemble_v2_rep_fragile_map": _weighted_image_space_mean([entry["v2_rep_fragile_map"] for entry in entries], weights),
        "ensemble_v2_hybrid_linear_stable_map": _weighted_image_space_mean([entry["v2_hybrid_linear_stable_map"] for entry in entries], weights),
        "ensemble_v2_hybrid_linear_fragile_map": _weighted_image_space_mean([entry["v2_hybrid_linear_fragile_map"] for entry in entries], weights),
        "ensemble_v2_hybrid_rank_stable_map": _weighted_image_space_mean([entry["v2_hybrid_rank_stable_map"] for entry in entries], weights),
        "ensemble_v2_hybrid_rank_fragile_map": _weighted_image_space_mean([entry["v2_hybrid_rank_fragile_map"] for entry in entries], weights),
        "ensemble_v2_gated_hybrid_stable_map": _weighted_image_space_mean([entry["v2_gated_hybrid_stable_map"] for entry in entries], weights),
        "ensemble_v2_gated_hybrid_fragile_map": _weighted_image_space_mean([entry["v2_gated_hybrid_fragile_map"] for entry in entries], weights),
        "ensemble_v1_contribution": _weighted_image_space_mean([_token_scores_to_image_score_map(entry["bundle"], minmax_normalize(entry["v1_contribution"]), int(config["attack_backbone"]["input_size"])) for entry in entries], weights),
        "ensemble_v1_stability": _weighted_image_space_mean([_token_scores_to_image_score_map(entry["bundle"], minmax_normalize(entry["v1_stability"]), int(config["attack_backbone"]["input_size"])) for entry in entries], weights),
        "ensemble_v2_contribution": _weighted_image_space_mean([_token_scores_to_image_score_map(entry["bundle"], minmax_normalize(entry["v2_contribution"]), int(config["attack_backbone"]["input_size"])) for entry in entries], weights),
        "ensemble_weights": weights.detach().cpu().tolist(),
        "per_surrogate_rep_stability_mean": {entry["name"]: entry["rep_stability_mean"] for entry in entries},
        "per_surrogate_rep_stability_std": {entry["name"]: entry["rep_stability_std"] for entry in entries},
        "per_surrogate_grad_stability_mean": {entry["name"]: entry["grad_stability_mean"] for entry in entries},
        "per_surrogate_grad_stability_std": {entry["name"]: entry["grad_stability_std"] for entry in entries},
        "per_surrogate_hybrid_linear_stability_mean": {entry["name"]: entry["hybrid_linear_stability_mean"] for entry in entries},
        "per_surrogate_hybrid_linear_stability_std": {entry["name"]: entry["hybrid_linear_stability_std"] for entry in entries},
        "per_surrogate_hybrid_rank_stability_mean": {entry["name"]: entry["hybrid_rank_stability_mean"] for entry in entries},
        "per_surrogate_hybrid_rank_stability_std": {entry["name"]: entry["hybrid_rank_stability_std"] for entry in entries},
        "per_surrogate_gated_alpha_mean": {entry["name"]: entry["gated_alpha_mean"] for entry in entries},
        "per_surrogate_gated_alpha_std": {entry["name"]: entry["gated_alpha_std"] for entry in entries},
        "per_surrogate_gated_alpha_min": {entry["name"]: entry["gated_alpha_min"] for entry in entries},
        "per_surrogate_gated_alpha_max_observed": {entry["name"]: entry["gated_alpha_max_observed"] for entry in entries},
        "per_surrogate_gated_hybrid_stability_mean": {entry["name"]: entry["gated_hybrid_stability_mean"] for entry in entries},
        "per_surrogate_gated_hybrid_stability_std": {entry["name"]: entry["gated_hybrid_stability_std"] for entry in entries},
        "per_surrogate_token_shape": {entry["name"]: entry["token_shape"] for entry in entries},
        "per_surrogate_feature_shape": {entry["name"]: entry["feature_shape"] for entry in entries},
        "per_surrogate_score_map_shape": {entry["name"]: list(entry["v2_stable_map"].shape) for entry in entries},
        "ensemble_rep_stability_mean": float(sum(weights[idx].item() * entries[idx]["rep_stability_mean"] for idx in range(len(entries)))),
        "ensemble_rep_stability_std": float(sum(weights[idx].item() * entries[idx]["rep_stability_std"] for idx in range(len(entries)))),
        "ensemble_grad_stability_mean": float(sum(weights[idx].item() * entries[idx]["grad_stability_mean"] for idx in range(len(entries)))),
        "ensemble_grad_stability_std": float(sum(weights[idx].item() * entries[idx]["grad_stability_std"] for idx in range(len(entries)))),
        "ensemble_hybrid_linear_stability_mean": float(sum(weights[idx].item() * entries[idx]["hybrid_linear_stability_mean"] for idx in range(len(entries)))),
        "ensemble_hybrid_linear_stability_std": float(sum(weights[idx].item() * entries[idx]["hybrid_linear_stability_std"] for idx in range(len(entries)))),
        "ensemble_hybrid_rank_stability_mean": float(sum(weights[idx].item() * entries[idx]["hybrid_rank_stability_mean"] for idx in range(len(entries)))),
        "ensemble_hybrid_rank_stability_std": float(sum(weights[idx].item() * entries[idx]["hybrid_rank_stability_std"] for idx in range(len(entries)))),
        "ensemble_gated_alpha_mean": float(sum(weights[idx].item() * entries[idx]["gated_alpha_mean"] for idx in range(len(entries)))),
        "ensemble_gated_alpha_std": float(sum(weights[idx].item() * entries[idx]["gated_alpha_std"] for idx in range(len(entries)))),
        "ensemble_gated_alpha_min": float(sum(weights[idx].item() * entries[idx]["gated_alpha_min"] for idx in range(len(entries)))),
        "ensemble_gated_alpha_max_observed": float(sum(weights[idx].item() * entries[idx]["gated_alpha_max_observed"] for idx in range(len(entries)))),
        "ensemble_gated_hybrid_stability_mean": float(sum(weights[idx].item() * entries[idx]["gated_hybrid_stability_mean"] for idx in range(len(entries)))),
        "ensemble_gated_hybrid_stability_std": float(sum(weights[idx].item() * entries[idx]["gated_hybrid_stability_std"] for idx in range(len(entries)))),
        "surrogate_names": [entry["name"] for entry in entries],
        "per_surrogate_patch_grid": {entry["name"]: entry["patch_grid"] for entry in entries},
        "ensemble_score_map_shape": list(_weighted_image_space_mean([entry["v2_stable_map"] for entry in entries], weights).shape),
    }
    return aggregated


def prepare_sample_masks(
    bundles: list[AttackBackboneBundle],
    adv_by_surrogate: Dict[str, torch.Tensor],
    prepared: Dict[str, Dict[str, torch.Tensor]],
    config: Dict,
    variant_name: str,
    ensemble_weights: torch.Tensor,
) -> Dict:
    per_surrogate_state = _compute_per_surrogate_score_state(bundles, adv_by_surrogate, prepared, config, variant_name)
    score_state = _aggregate_score_state(per_surrogate_state, ensemble_weights, config)
    masks, diagnostics = _build_masks_from_score_maps(score_state, config, variant_name)
    return {"score_state": score_state, "masks": masks, "diagnostics": diagnostics}


def _entropy(weights: torch.Tensor) -> float:
    probs = weights.clamp_min(1e-8)
    return float((-(probs * probs.log()).sum()).item())


def _dynamic_weights_from_progress(
    current_global_losses: torch.Tensor,
    initial_global_losses: torch.Tensor,
    previous_weights: torch.Tensor,
    config: Dict,
) -> tuple[torch.Tensor, Dict[str, List[float]]]:
    dynamic_cfg = config.get("ensemble", {}).get("dynamic", {})
    temperature = float(dynamic_cfg.get("temperature", 1.0))
    ema_momentum = float(dynamic_cfg.get("ema_momentum", 0.9))
    min_weight = float(dynamic_cfg.get("min_weight", 0.05))
    max_weight = float(dynamic_cfg.get("max_weight", 0.90))
    progress = (initial_global_losses - current_global_losses) / initial_global_losses.abs().clamp_min(1e-8)
    slow_score = -progress
    raw_weights = torch.softmax(slow_score / max(temperature, 1e-8), dim=0)
    ema_weights = ema_momentum * previous_weights + (1.0 - ema_momentum) * raw_weights
    final_weights = _normalize_weights(ema_weights, min_weight=min_weight, max_weight=max_weight)
    return final_weights, {
        "progress": progress.detach().cpu().tolist(),
        "slow_score": slow_score.detach().cpu().tolist(),
        "raw_weight": raw_weights.detach().cpu().tolist(),
        "ema_weight": ema_weights.detach().cpu().tolist(),
        "final_weight": final_weights.detach().cpu().tolist(),
    }


def _compute_per_surrogate_losses(
    bundles: list[AttackBackboneBundle],
    adv: torch.Tensor,
    source_image: Image.Image,
    prepared: Dict[str, Dict[str, torch.Tensor]],
    masks: Dict[str, torch.Tensor | None],
    variant_name: str,
    config: Dict,
) -> Dict:
    spec = _variant_spec(variant_name, config)
    lambda_d_local = float(spec.get("lambda_d_override", config["attack"]["lambda_d"]))
    margin_delta = float(spec.get("margin_delta", 0.0))
    drop_form = str(spec.get("drop_form", "hard_drop"))
    soft_fragile_mask = _compute_soft_fragile_mask(masks, adv.device)
    per_losses = []

    for bundle in bundles:
        source_tensor = _pil_to_batch(source_image, bundle.preprocess_pil, adv.device)
        target_feature = prepared[bundle.name]["target_feature"]
        adv_input = adv
        adv_features = _forward_image_features(bundle, adv_input)
        loss_global = _compute_alignment_loss_from_features(adv_features, target_feature).mean()
        total = config["attack"]["lambda_g"] * loss_global
        loss_sta = torch.tensor(0.0, device=adv.device)
        loss_drop = torch.tensor(0.0, device=adv.device)
        loss_cons = torch.tensor(0.0, device=adv.device)

        if spec["kind"] == "v1":
            if spec["use_stable"] and masks["stable"] is not None:
                masked_adv = masks["stable"] * adv_input + (1.0 - masks["stable"]) * source_tensor
                loss_sta = _compute_alignment_loss_from_features(_forward_image_features(bundle, masked_adv), target_feature).mean()
                total = total + config["attack"]["lambda_s"] * loss_sta
            if spec["use_fragile"] and masks["fragile"] is not None:
                masked_adv = masks["fragile"] * adv_input + (1.0 - masks["fragile"]) * source_tensor
                loss_drop = _compute_alignment_loss_from_features(_forward_image_features(bundle, masked_adv), target_feature).mean()
                total = total + config["attack"]["lambda_f"] * loss_drop
        else:
            if spec["use_stable"] and masks["stable"] is not None:
                stable_mask = masks["stable"].to(adv.device)
                x_adv_sta = stable_mask * adv_input + (1.0 - stable_mask) * source_tensor
                loss_sta = _compute_alignment_loss_from_features(_forward_image_features(bundle, x_adv_sta), target_feature).mean()
                total = total + config["attack"]["lambda_s"] * loss_sta
            if spec["use_drop"] and masks["fragile"] is not None:
                adv_sim = _cosine_similarity_from_features(adv_features, target_feature).mean()
                if drop_form == "soft_drop" and soft_fragile_mask is not None:
                    x_adv_not_fra = (1.0 - soft_fragile_mask) * adv_input + soft_fragile_mask * source_tensor
                    drop_sim = _cosine_similarity_from_features(_forward_image_features(bundle, x_adv_not_fra), target_feature).mean()
                    loss_drop = 1.0 - drop_sim
                else:
                    fragile_mask = masks["fragile"].to(adv.device)
                    x_adv_not_fra = (1.0 - fragile_mask) * adv_input + fragile_mask * source_tensor
                    drop_sim = _cosine_similarity_from_features(_forward_image_features(bundle, x_adv_not_fra), target_feature).mean()
                    if drop_form == "margin_drop":
                        loss_drop = torch.relu(adv_sim - drop_sim - margin_delta)
                    else:
                        loss_drop = 1.0 - drop_sim
                total = total + lambda_d_local * loss_drop
            if spec["use_cons"]:
                cons_terms = []
                for view_index in range(config["stability"]["num_views"]):
                    augmented = apply_weak_augmentations(adv_input, config["stability"], view_index)
                    cons_terms.append(_compute_alignment_loss_from_features(_forward_image_features(bundle, augmented), target_feature).mean())
                loss_cons = torch.stack(cons_terms).mean()
                total = total + config["attack"]["lambda_c"] * loss_cons

        per_losses.append(
            {
                "name": bundle.name,
                "loss_global": loss_global,
                "loss_sta": loss_sta,
                "loss_drop": loss_drop,
                "loss_cons": loss_cons,
                "loss_total": total,
            }
        )

    return {"per_surrogate_losses": per_losses}


def _run_single_variant_attack(
    bundles: list[AttackBackboneBundle],
    source_image: Image.Image,
    prepared: Dict[str, Dict[str, torch.Tensor]],
    variant_name: str,
    config: Dict,
    initial_weights: torch.Tensor,
) -> tuple[torch.Tensor, Dict[str, object], list[Dict[str, object]]]:
    spec = _variant_spec(variant_name, config)
    base_bundle = bundles[0]
    adv = prepared[base_bundle.name]["source_tensor"].clone().detach()
    epsilon = config["attack"]["epsilon"]
    alpha = config["attack"]["alpha"]
    current_masks = None
    score_snapshot = None
    num_mask_updates = 0
    weight_history = []
    current_weights = initial_weights.clone().to(adv.device)
    weight_entropies = []

    initial_global_losses = torch.tensor(
        [
            float((1.0 - _cosine_similarity(prepared[bundle.name]["source_feature"], prepared[bundle.name]["target_feature"]).mean()).item())
            for bundle in bundles
        ],
        device=adv.device,
    )

    initial_metrics = {
        bundle.name: {
            "target_similarity_clean": float(
                _cosine_similarity(prepared[bundle.name]["source_feature"], prepared[bundle.name]["target_feature"]).mean().item()
            )
        }
        for bundle in bundles
    }

    initial_snapshot = prepare_sample_masks(
        bundles=bundles,
        adv_by_surrogate={bundle.name: prepared[bundle.name]["source_tensor"] for bundle in bundles},
        prepared=prepared,
        config=config,
        variant_name="satd_v2_full" if variant_name == "global_only" else variant_name,
        ensemble_weights=current_weights,
    )
    score_snapshot = initial_snapshot["score_state"]
    if current_masks is None and (spec["use_stable"] or spec["use_drop"]):
        current_masks = initial_snapshot["masks"]
        num_mask_updates += 1

    for step in range(config["attack"]["steps"]):
        adv_by_surrogate = {bundle.name: adv for bundle in bundles}
        if (spec["use_stable"] or spec["use_drop"]) and _should_refresh_masks(step, spec["mask_update_mode"], spec["mask_update_period"], current_masks):
            prepared_masks = prepare_sample_masks(
                bundles=bundles,
                adv_by_surrogate=adv_by_surrogate,
                prepared=prepared,
                config=config,
                variant_name=variant_name,
                ensemble_weights=current_weights,
            )
            current_masks = prepared_masks["masks"]
            score_snapshot = prepared_masks["score_state"]
            num_mask_updates += 1
        elif current_masks is None:
            current_masks = {"stable": None, "fragile": None}

        adv.requires_grad_(True)
        losses_state = _compute_per_surrogate_losses(
            bundles=bundles,
            adv=adv,
            source_image=source_image,
            prepared=prepared,
            masks=current_masks,
            variant_name=variant_name,
            config=config,
        )
        per_losses = losses_state["per_surrogate_losses"]
        loss_vector = torch.stack([entry["loss_total"] for entry in per_losses], dim=0)
        global_loss_vector = torch.stack([entry["loss_global"] for entry in per_losses], dim=0)

        if config.get("ensemble", {}).get("mode", "mean") == "dynamic_foa" and config.get("ensemble", {}).get("dynamic", {}).get("enabled", False):
            if step % max(1, int(config["ensemble"]["dynamic"].get("update_period", 1))) == 0:
                current_weights, dynamic_diag = _dynamic_weights_from_progress(
                    current_global_losses=global_loss_vector.detach(),
                    initial_global_losses=initial_global_losses,
                    previous_weights=current_weights.detach(),
                    config=config,
                )
            else:
                dynamic_diag = {
                    "progress": [0.0 for _ in bundles],
                    "raw_weight": current_weights.detach().cpu().tolist(),
                    "ema_weight": current_weights.detach().cpu().tolist(),
                    "final_weight": current_weights.detach().cpu().tolist(),
                }
        else:
            dynamic_diag = {
                "progress": [0.0 for _ in bundles],
                "slow_score": [0.0 for _ in bundles],
                "raw_weight": current_weights.detach().cpu().tolist(),
                "ema_weight": current_weights.detach().cpu().tolist(),
                "final_weight": current_weights.detach().cpu().tolist(),
            }

        total_loss = torch.sum(current_weights * loss_vector)
        grad = torch.autograd.grad(total_loss, adv, retain_graph=False, create_graph=False)[0]
        if not torch.isfinite(grad).all():
            raise RuntimeError(f"Non-finite gradient detected for variant={variant_name} at step={step}.")
        adv = adv.detach() - alpha * grad.sign()
        source_tensor = prepared[base_bundle.name]["source_tensor"]
        adv = torch.max(torch.min(adv, source_tensor + epsilon), source_tensor - epsilon)
        adv = adv.clamp(config["attack"]["clamp_min"], config["attack"]["clamp_max"]).detach()
        if not torch.isfinite(adv).all():
            raise RuntimeError(f"Non-finite adversarial tensor detected for variant={variant_name} at step={step}.")

        weight_entropies.append(_entropy(current_weights.detach()))
        for idx, entry in enumerate(per_losses):
            weight_history.append(
                {
                    "step": step,
                    "surrogate_name": entry["name"],
                    "global_loss_initial": float(initial_global_losses[idx].item()),
                    "global_loss_current": float(entry["loss_global"].detach().item()),
                    "progress": float(dynamic_diag["progress"][idx]),
                    "slow_score": float(dynamic_diag["slow_score"][idx]),
                    "raw_weight": float(dynamic_diag["raw_weight"][idx]),
                    "ema_weight": float(dynamic_diag["ema_weight"][idx]),
                    "final_weight": float(dynamic_diag["final_weight"][idx]),
                }
            )

    final_metrics = {}
    for bundle in bundles:
        target_feature = prepared[bundle.name]["target_feature"]
        source_feature = prepared[bundle.name]["source_feature"]
        with torch.no_grad():
            adv_feature = _forward_image_features(bundle, adv)
        target_similarity_adv = float(_cosine_similarity(adv_feature, target_feature).mean().item())
        final_metrics[bundle.name] = {
            "target_similarity_adv": target_similarity_adv,
            "delta_target_similarity": target_similarity_adv - initial_metrics[bundle.name]["target_similarity_clean"],
            "global_loss_final": 1.0 - target_similarity_adv,
        }

    matched_diag = {}
    if score_snapshot is not None:
        stability_mode = str(spec.get("stability_override", config.get("attribution", {}).get("stability_mode", "")))
        hybrid_mean = 0.0
        hybrid_std = 0.0
        if stability_mode == "hybrid_linear":
            hybrid_mean = score_snapshot.get("ensemble_hybrid_linear_stability_mean", 0.0)
            hybrid_std = score_snapshot.get("ensemble_hybrid_linear_stability_std", 0.0)
        elif stability_mode == "hybrid_rank":
            hybrid_mean = score_snapshot.get("ensemble_hybrid_rank_stability_mean", 0.0)
            hybrid_std = score_snapshot.get("ensemble_hybrid_rank_stability_std", 0.0)
        elif stability_mode == "gated_hybrid":
            hybrid_mean = score_snapshot.get("ensemble_gated_hybrid_stability_mean", 0.0)
            hybrid_std = score_snapshot.get("ensemble_gated_hybrid_stability_std", 0.0)
        matched_diag = {
            "score_aggregation": config.get("satd_raw", {}).get("score_aggregation", "image_space_mean"),
            "mask_source": config.get("satd_raw", {}).get("mask_source", "ensemble"),
            "num_surrogates": len(bundles),
            "surrogate_names": [bundle.name for bundle in bundles],
            "per_surrogate_patch_grid": score_snapshot["per_surrogate_patch_grid"],
            "ensemble_score_map_shape": score_snapshot["ensemble_score_map_shape"],
            "per_surrogate_rep_stability_mean": score_snapshot["per_surrogate_rep_stability_mean"],
            "per_surrogate_rep_stability_std": score_snapshot["per_surrogate_rep_stability_std"],
            "per_surrogate_grad_stability_mean": score_snapshot["per_surrogate_grad_stability_mean"],
            "per_surrogate_grad_stability_std": score_snapshot["per_surrogate_grad_stability_std"],
            "per_surrogate_hybrid_linear_stability_mean": score_snapshot["per_surrogate_hybrid_linear_stability_mean"],
            "per_surrogate_hybrid_linear_stability_std": score_snapshot["per_surrogate_hybrid_linear_stability_std"],
            "per_surrogate_hybrid_rank_stability_mean": score_snapshot["per_surrogate_hybrid_rank_stability_mean"],
            "per_surrogate_hybrid_rank_stability_std": score_snapshot["per_surrogate_hybrid_rank_stability_std"],
            "per_surrogate_gated_alpha_mean": score_snapshot["per_surrogate_gated_alpha_mean"],
            "per_surrogate_gated_alpha_std": score_snapshot["per_surrogate_gated_alpha_std"],
            "per_surrogate_gated_alpha_min": score_snapshot["per_surrogate_gated_alpha_min"],
            "per_surrogate_gated_alpha_max_observed": score_snapshot["per_surrogate_gated_alpha_max_observed"],
            "per_surrogate_gated_hybrid_stability_mean": score_snapshot["per_surrogate_gated_hybrid_stability_mean"],
            "per_surrogate_gated_hybrid_stability_std": score_snapshot["per_surrogate_gated_hybrid_stability_std"],
            "ensemble_rep_stability_mean": score_snapshot["ensemble_rep_stability_mean"],
            "ensemble_rep_stability_std": score_snapshot["ensemble_rep_stability_std"],
            "ensemble_grad_stability_mean": score_snapshot["ensemble_grad_stability_mean"],
            "ensemble_grad_stability_std": score_snapshot["ensemble_grad_stability_std"],
            "ensemble_gated_alpha_mean": score_snapshot.get("ensemble_gated_alpha_mean", 0.0),
            "ensemble_gated_alpha_std": score_snapshot.get("ensemble_gated_alpha_std", 0.0),
            "ensemble_gated_alpha_min": score_snapshot.get("ensemble_gated_alpha_min", 0.0),
            "ensemble_gated_alpha_max_observed": score_snapshot.get("ensemble_gated_alpha_max_observed", 0.0),
            "ensemble_hybrid_stability_mean": hybrid_mean,
            "ensemble_hybrid_stability_std": hybrid_std,
        }
    audit = {
        "num_mask_updates": int(num_mask_updates),
        "mask_update_mode": spec["mask_update_mode"] if spec["kind"] == "v2" else "static",
        "mask_update_period": int(spec["mask_update_period"] if spec["kind"] == "v2" else 0),
        "ensemble_mode": config.get("ensemble", {}).get("mode", "mean"),
        "ensemble_weights_initial": initial_weights.detach().cpu().tolist(),
        "ensemble_weights_final": current_weights.detach().cpu().tolist(),
        "ensemble_weight_entropy_mean": float(sum(weight_entropies) / max(1, len(weight_entropies))),
        "ensemble_weight_entropy_final": float(weight_entropies[-1] if weight_entropies else _entropy(current_weights.detach())),
        "per_surrogate_global_loss_initial": {bundle.name: float(initial_global_losses[idx].item()) for idx, bundle in enumerate(bundles)},
        "per_surrogate_global_loss_final": {bundle.name: float(final_metrics[bundle.name]["global_loss_final"]) for bundle in bundles},
        "per_surrogate_target_similarity_clean": {name: metrics["target_similarity_clean"] for name, metrics in initial_metrics.items()},
        "per_surrogate_target_similarity_adv": {name: metrics["target_similarity_adv"] for name, metrics in final_metrics.items()},
        "per_surrogate_delta_target_similarity": {name: metrics["delta_target_similarity"] for name, metrics in final_metrics.items()},
        **matched_diag,
    }
    return adv, audit, weight_history


def collect_satd_v2_debug(bundles: list[AttackBackboneBundle], config: Dict, row, device: torch.device) -> Dict:
    source_image = load_rgb_image(row.source_image_path)
    target_image = load_rgb_image(row.target_image_path)
    prepared = _prepare_targets_and_sources(bundles, source_image, target_image, device)
    adv_by_surrogate = {bundle.name: prepared[bundle.name]["source_tensor"] for bundle in bundles}
    weights = _compute_ensemble_weights(config, bundles).to(device)
    prepared_masks = prepare_sample_masks(
        bundles=bundles,
        adv_by_surrogate=adv_by_surrogate,
        prepared=prepared,
        config=config,
        variant_name="satd_v2_full",
        ensemble_weights=weights,
    )
    masks = prepared_masks["masks"]
    score_state = prepared_masks["score_state"]
    overlap = int(((masks["stable"] > 0) & (masks["fragile"] > 0)).sum().item()) if masks["stable"] is not None and masks["fragile"] is not None else 0

    debug = {
        "sample_id": int(row.sample_id),
        "surrogate_names": [bundle.name for bundle in bundles],
        "per_surrogate_patch_grid": score_state["per_surrogate_patch_grid"],
        "per_surrogate_token_shape": score_state["per_surrogate_token_shape"],
        "per_surrogate_feature_shape": score_state["per_surrogate_feature_shape"],
        "per_surrogate_score_map_shape": score_state["per_surrogate_score_map_shape"],
        "ensemble_score_map_shape": score_state["ensemble_score_map_shape"],
        "stable_map_shape": list(score_state["ensemble_v2_stable_map"].shape),
        "fragile_map_shape": list(score_state["ensemble_v2_fragile_map"].shape),
        "stable_mask_shape": list(masks["stable"].shape) if masks["stable"] is not None else None,
        "fragile_mask_shape": list(masks["fragile"].shape) if masks["fragile"] is not None else None,
        "stable_mask_coverage": float(masks["stable"].mean().item()) if masks["stable"] is not None else 0.0,
        "fragile_mask_coverage": float(masks["fragile"].mean().item()) if masks["fragile"] is not None else 0.0,
        "stable_fragile_overlap": overlap,
        "allow_stable_fragile_overlap": bool(config.get("satd_raw", {}).get("allow_stable_fragile_overlap", True)),
        "per_surrogate_grad_stability_mean": score_state["per_surrogate_grad_stability_mean"],
        "per_surrogate_grad_stability_std": score_state["per_surrogate_grad_stability_std"],
        "ensemble_grad_stability_mean": score_state["ensemble_grad_stability_mean"],
        "ensemble_grad_stability_std": score_state["ensemble_grad_stability_std"],
        "token_grad_valid": {entry["name"]: entry["token_grad_valid"] for entry in score_state["per_surrogate"]},
        "dynamic_weights_example": _dynamic_weights_from_progress(
            current_global_losses=torch.linspace(1.0, 0.7, steps=len(bundles), device=device),
            initial_global_losses=torch.ones(len(bundles), device=device),
            previous_weights=weights,
            config=config,
        )[1],
        "mean_weights_example": _compute_ensemble_weights(config, bundles).tolist(),
    }
    debug["mean_weights_sum"] = float(sum(debug["mean_weights_example"]))
    debug["dynamic_weights_sum"] = float(sum(debug["dynamic_weights_example"]["final_weight"]))
    debug["dynamic_weights_min"] = float(min(debug["dynamic_weights_example"]["final_weight"]))
    debug["dynamic_weights_max"] = float(max(debug["dynamic_weights_example"]["final_weight"]))

    adv = prepared[bundles[0].name]["source_tensor"].clone().detach().requires_grad_(True)
    losses_state = _compute_per_surrogate_losses(
        bundles=bundles,
        adv=adv,
        source_image=source_image,
        prepared=prepared,
        masks=prepared_masks["masks"],
        variant_name="satd_v2_full",
        config=config,
    )
    total_loss = torch.sum(weights * torch.stack([entry["loss_total"] for entry in losses_state["per_surrogate_losses"]], dim=0))
    grad = torch.autograd.grad(total_loss, adv, retain_graph=False, create_graph=False)[0]
    debug["mean_ensemble_backward_ok"] = bool(torch.isfinite(grad).all())
    debug["fallback_triggered"] = False
    return debug


def run_foa_attack_entry() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    validate_experiment_type(config, "foa")
    set_seed(config["seed"])

    output_dir = ensure_dir(config["output_dir"])
    logs_dir = ensure_dir(output_dir / "logs")
    logger = setup_logging(logs_dir / "attack.log")

    device = choose_device(config["device"])
    bundles, surrogate_diagnostics = load_surrogate_ensemble(config, device)
    failed_pretrained = [item for item in surrogate_diagnostics if not bool(item.get("pretrained_loaded", False))]
    if failed_pretrained:
        names = [str(item.get("surrogate_name", "")) for item in failed_pretrained]
        raise RuntimeError(f"Refusing to run attack with non-pretrained surrogates: {names}")
    _save_surrogate_weight_status(output_dir, surrogate_diagnostics)
    save_yaml(config, output_dir / "config_used.yaml")

    pairs_df = build_pairs_from_config(config)
    pairs_df.to_csv(output_dir / "pairs.csv", index=False)
    logger.info("Loaded %d FOA pairs with %d surrogates", len(pairs_df), len(bundles))
    pretrained_audit = _build_backbone_pretrained_audit(bundles, pairs_df, device)
    with (output_dir / "backbone_pretrained_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(pretrained_audit, handle, indent=2, ensure_ascii=False)

    metadata_records = []
    diagnostic_records = []
    weight_records = []
    initial_weights = _compute_ensemble_weights(config, bundles).to(device)

    for row in tqdm(pairs_df.itertuples(index=False), total=len(pairs_df)):
        source_image = load_rgb_image(row.source_image_path)
        target_image = load_rgb_image(row.target_image_path)
        prepared = _prepare_targets_and_sources(bundles, source_image, target_image, device)

        for variant_name in config["variants"]:
            start_time = time.time()
            adv, attack_audit, weight_history = _run_single_variant_attack(
                bundles=bundles,
                source_image=source_image,
                prepared=prepared,
                variant_name=variant_name,
                config=config,
                initial_weights=initial_weights,
            )
            elapsed = time.time() - start_time
            for row_item in weight_history:
                weight_records.append({"sample_id": row.sample_id, "variant": variant_name, **row_item})

            prepared_masks = prepare_sample_masks(
                bundles=bundles,
                adv_by_surrogate={bundle.name: adv for bundle in bundles},
                prepared=prepared,
                config=config,
                variant_name=variant_name if _is_mask_based_variant(variant_name) else "satd_v2_full",
                ensemble_weights=torch.tensor(attack_audit["ensemble_weights_final"], device=device),
            )
            for item in prepared_masks["diagnostics"]:
                diagnostic_records.append({**item, "sample_id": row.sample_id, "variant": variant_name})
            coverage_diag = prepared_masks["diagnostics"][0] if prepared_masks["diagnostics"] else {}

            adv_rel = ""
            if config.get("save_adv_images", True):
                adv_dir = ensure_dir(output_dir / "adv_images" / variant_name)
                adv_path = adv_dir / f"{row.sample_id:05d}.png"
                _save_image_tensor(adv, adv_path)
                adv_rel = str(adv_path)

            delta = adv - prepared[bundles[0].name]["source_tensor"]
            perturb_linf = float(delta.abs().amax().item())
            perturb_l2 = float(delta.view(delta.shape[0], -1).norm(p=2, dim=1).mean().item())
            perturb_mean_abs = float(delta.abs().mean().item())
            stable_mask = prepared_masks["masks"]["stable"]
            fragile_mask = prepared_masks["masks"]["fragile"]
            spec = _variant_spec(variant_name, config)
            drop_metrics = _compute_drop_metrics(
                bundles=bundles,
                adv=adv,
                prepared=prepared,
                masks=prepared_masks["masks"],
                variant_name=variant_name,
                config=config,
                ensemble_weights=torch.tensor(attack_audit["ensemble_weights_final"], device=device),
            )

            overlap_count = 0
            overlap_ratio = 0.0
            if stable_mask is not None and fragile_mask is not None and _is_mask_based_variant(variant_name):
                overlap_bool = (stable_mask > 0) & (fragile_mask > 0)
                overlap_count = int(overlap_bool.sum().item())
                total_pixels = int(overlap_bool.numel())
                overlap_ratio = float(overlap_count / max(1, total_pixels))

            metadata_records.append(
                {
                    "sample_id": row.sample_id,
                    "variant": variant_name,
                    "source_image_path": row.source_image_path,
                    "target_image_path": row.target_image_path,
                    "target_keywords": row.target_keywords,
                    "adv_image_path": adv_rel,
                    "contribution_mode": config["attribution"].get("mode"),
                    "stability_mode": spec.get("stability_override", config["attribution"].get("stability_mode")),
                    "score_aggregation": attack_audit.get("score_aggregation"),
                    "mask_source": attack_audit.get("mask_source"),
                    "num_surrogates": attack_audit.get("num_surrogates"),
                    "surrogate_names": json.dumps(attack_audit.get("surrogate_names")),
                    "ensemble_mode": attack_audit.get("ensemble_mode"),
                    "ensemble_weights_initial": json.dumps(attack_audit.get("ensemble_weights_initial")),
                    "ensemble_weights_final": json.dumps(attack_audit.get("ensemble_weights_final")),
                    "ensemble_weight_entropy_mean": attack_audit.get("ensemble_weight_entropy_mean"),
                    "ensemble_weight_entropy_final": attack_audit.get("ensemble_weight_entropy_final"),
                    "per_surrogate_patch_grid": json.dumps(attack_audit.get("per_surrogate_patch_grid")),
                    "ensemble_score_map_shape": json.dumps(attack_audit.get("ensemble_score_map_shape")),
                    "stable_mask_coverage": float(stable_mask.mean().item()) if stable_mask is not None else 0.0,
                    "fragile_mask_coverage": float(fragile_mask.mean().item()) if fragile_mask is not None else 0.0,
                    "stable_token_coverage": float(coverage_diag.get("stable_token_coverage", 0.0)),
                    "fragile_token_coverage": float(coverage_diag.get("fragile_token_coverage", 0.0)),
                    "stable_image_mask_mean": float(coverage_diag.get("stable_image_mask_mean", 0.0)),
                    "fragile_image_mask_mean": float(coverage_diag.get("fragile_image_mask_mean", 0.0)),
                    "stable_image_mask_nonzero_ratio": float(coverage_diag.get("stable_image_mask_nonzero_ratio", 0.0)),
                    "fragile_image_mask_nonzero_ratio": float(coverage_diag.get("fragile_image_mask_nonzero_ratio", 0.0)),
                    "disjoint_strategy": str(coverage_diag.get("disjoint_strategy", config.get("satd_raw", {}).get("disjoint_strategy", "remove_overlap"))),
                    "drop_form": spec.get("drop_form", "no_drop"),
                    "hybrid_alpha": float(spec.get("hybrid_alpha", 0.0) or 0.0),
                    "alpha_max": float(spec.get("gated_alpha_max", 0.0) or 0.0) if spec.get("stability_override") == "gated_hybrid" else 0.0,
                    "gated_alpha_max": float(spec.get("gated_alpha_max", 0.0) or 0.0) if spec.get("stability_override") == "gated_hybrid" else 0.0,
                    "lambda_drop": float(spec.get("lambda_d_override", config["attack"]["lambda_d"])) if spec.get("use_drop") else 0.0,
                    "margin_delta": float(spec.get("margin_delta", 0.0)),
                    "soft_temperature": float(spec.get("soft_temperature", 0.0)) if spec.get("drop_form") == "soft_drop" else 0.0,
                    "stable_fragile_overlap_count": overlap_count,
                    "stable_fragile_overlap_ratio": overlap_ratio,
                    "sim_adv_target": drop_metrics["sim_adv_target"],
                    "sim_drop_target": drop_metrics["sim_drop_target"],
                    "drop_dependency_gap": drop_metrics["drop_dependency_gap"],
                    "drop_loss_value": drop_metrics["drop_loss_value"],
                    "stable_retention_sim": drop_metrics["stable_retention_sim"],
                    "fragile_removed_sim": drop_metrics["fragile_removed_sim"],
                    "soft_fra_mask_mean": drop_metrics["soft_fra_mask_mean"],
                    "soft_fra_mask_min": drop_metrics["soft_fra_mask_min"],
                    "soft_fra_mask_max": drop_metrics["soft_fra_mask_max"],
                    "soft_fra_mask_nonzero_ratio": drop_metrics["soft_fra_mask_nonzero_ratio"],
                    "per_surrogate_global_loss_initial": json.dumps(attack_audit.get("per_surrogate_global_loss_initial")),
                    "per_surrogate_global_loss_final": json.dumps(attack_audit.get("per_surrogate_global_loss_final")),
                    "per_surrogate_target_similarity_clean": json.dumps(attack_audit.get("per_surrogate_target_similarity_clean")),
                    "per_surrogate_target_similarity_adv": json.dumps(attack_audit.get("per_surrogate_target_similarity_adv")),
                    "per_surrogate_delta_target_similarity": json.dumps(attack_audit.get("per_surrogate_delta_target_similarity")),
                    "per_surrogate_rep_stability_mean": json.dumps(attack_audit.get("per_surrogate_rep_stability_mean")),
                    "per_surrogate_rep_stability_std": json.dumps(attack_audit.get("per_surrogate_rep_stability_std")),
                    "per_surrogate_grad_stability_mean": json.dumps(attack_audit.get("per_surrogate_grad_stability_mean")),
                    "per_surrogate_grad_stability_std": json.dumps(attack_audit.get("per_surrogate_grad_stability_std")),
                    "per_surrogate_hybrid_linear_stability_mean": json.dumps(attack_audit.get("per_surrogate_hybrid_linear_stability_mean")),
                    "per_surrogate_hybrid_linear_stability_std": json.dumps(attack_audit.get("per_surrogate_hybrid_linear_stability_std")),
                    "per_surrogate_hybrid_rank_stability_mean": json.dumps(attack_audit.get("per_surrogate_hybrid_rank_stability_mean")),
                    "per_surrogate_hybrid_rank_stability_std": json.dumps(attack_audit.get("per_surrogate_hybrid_rank_stability_std")),
                    "per_surrogate_gated_alpha_mean": json.dumps(attack_audit.get("per_surrogate_gated_alpha_mean")),
                    "per_surrogate_gated_alpha_std": json.dumps(attack_audit.get("per_surrogate_gated_alpha_std")),
                    "per_surrogate_gated_alpha_min": json.dumps(attack_audit.get("per_surrogate_gated_alpha_min")),
                    "per_surrogate_gated_alpha_max_observed": json.dumps(attack_audit.get("per_surrogate_gated_alpha_max_observed")),
                    "per_surrogate_gated_hybrid_stability_mean": json.dumps(attack_audit.get("per_surrogate_gated_hybrid_stability_mean")),
                    "per_surrogate_gated_hybrid_stability_std": json.dumps(attack_audit.get("per_surrogate_gated_hybrid_stability_std")),
                    "rep_stability_mean": attack_audit.get("ensemble_rep_stability_mean"),
                    "rep_stability_std": attack_audit.get("ensemble_rep_stability_std"),
                    "ensemble_grad_stability_mean": attack_audit.get("ensemble_grad_stability_mean"),
                    "ensemble_grad_stability_std": attack_audit.get("ensemble_grad_stability_std"),
                    "grad_stability_mean": attack_audit.get("ensemble_grad_stability_mean"),
                    "grad_stability_std": attack_audit.get("ensemble_grad_stability_std"),
                    "gated_alpha_mean": attack_audit.get("ensemble_gated_alpha_mean", 0.0),
                    "gated_alpha_std": attack_audit.get("ensemble_gated_alpha_std", 0.0),
                    "gated_alpha_min": attack_audit.get("ensemble_gated_alpha_min", 0.0),
                    "gated_alpha_max_observed": attack_audit.get("ensemble_gated_alpha_max_observed", 0.0),
                    "hybrid_stability_mean": attack_audit.get("ensemble_hybrid_stability_mean", 0.0),
                    "hybrid_stability_std": attack_audit.get("ensemble_hybrid_stability_std", 0.0),
                    "gated_stability_mean": attack_audit.get("ensemble_hybrid_stability_mean", 0.0) if spec.get("stability_override") == "gated_hybrid" else 0.0,
                    "gated_stability_std": attack_audit.get("ensemble_hybrid_stability_std", 0.0) if spec.get("stability_override") == "gated_hybrid" else 0.0,
                    "mask_update_mode": attack_audit.get("mask_update_mode"),
                    "mask_update_period": attack_audit.get("mask_update_period"),
                    "num_mask_updates": attack_audit.get("num_mask_updates"),
                    "perturb_linf": perturb_linf,
                    "perturb_l2": perturb_l2,
                    "perturb_mean_abs": perturb_mean_abs,
                    "num_steps": config["attack"]["steps"],
                    "epsilon": config["attack"]["epsilon"],
                    "alpha": config["attack"]["alpha"],
                    "runtime_sec": elapsed,
                }
            )

    save_records(metadata_records, output_dir / "attack_metadata.csv")
    save_records(diagnostic_records, output_dir / "control_diagnostics.csv")
    save_records(weight_records, output_dir / "ensemble_weights.csv")


__all__ = [
    "collect_satd_v2_debug",
    "prepare_sample_masks",
    "run_foa_attack_entry",
]
