"""Configuration loading, normalization, and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml


def _normalize_benchmark_config(data: Dict[str, Any]) -> Dict[str, Any]:
    """Project the benchmark config into the legacy FOA config shape.

    The benchmark config keeps its richer sections, but we also synthesize the
    legacy keys so existing stage-1/2/3 scripts continue to work unchanged.
    """
    experiment = data.get("experiment", {})
    data_cfg = data.get("data", {})
    budget_cfg = data.get("attack_budget", {})
    satd_cfg = data.get("satd", {})
    surrogates_cfg = data.get("surrogates", {})
    caption_cfg = data.get("caption", {})
    semantic_cfg = data.get("semantic_judge", {})
    keyword_cfg = data.get("keyword_scoring", {})
    outputs_cfg = data.get("outputs", {})
    methods_cfg = data.get("methods", {})
    ensemble_cfg = data.get("ensemble", {})

    run_id = experiment.get("run_id", "foa_benchmark")
    output_root = experiment.get("output_dir", "outputs")
    output_dir = str((Path(output_root) / run_id).as_posix())

    enabled_models: List[Dict[str, Any]] = [model for model in surrogates_cfg.get("models", []) if model.get("enabled", True)]
    primary_model = enabled_models[0] if enabled_models else {}
    fallback_model = enabled_models[1] if len(enabled_models) > 1 else {}

    attack_backbone = {
        "type": primary_model.get("type", "open_clip_vit"),
        "model_name": primary_model.get("name", "ViT-B-32"),
        "pretrained": primary_model.get("pretrained", ""),
        "input_size": data_cfg.get("image_size", 224),
        "hook_layer": primary_model.get("hook_layer", -3),
        "freeze_weights": primary_model.get("freeze_weights", True),
        "auto_fallback_on_graph_error": True,
    }
    fallback_attack_backbone = {
        "type": fallback_model.get("type", "timm_vit"),
        "model_name": fallback_model.get("name", "deit_small_patch16_224"),
        "pretrained": fallback_model.get("pretrained", False),
        "input_size": data_cfg.get("image_size", 224),
        "hook_layer": fallback_model.get("hook_layer", -3),
    }

    direct_methods = methods_cfg.get("direct_comparison", [])
    enabled_direct_method_names = [
        item.get("name", "")
        for item in direct_methods
        if item.get("enabled", False) and item.get("name") and item.get("type") == "satd_internal"
    ]
    plugin_methods = methods_cfg.get("plug_in", [])
    enabled_plugin_names = [
        item.get("name", "")
        for item in plugin_methods
        if item.get("enabled", False) and item.get("name")
    ]
    variants = enabled_direct_method_names + enabled_plugin_names
    if not variants:
        variants = [
            "global_only",
            "satd_v2_full",
            "contribution_matched",
            "random_split",
            "shuffled_stability",
            "full_satd_v1",
        ]

    legacy_stability_cfg = satd_cfg.get("stability_augmentations", {})
    augmentations_cfg = satd_cfg.get("augmentations", legacy_stability_cfg)
    mask_smoothing_cfg = satd_cfg.get("mask_smoothing", {})
    mask_update_cfg = satd_cfg.get("mask_update", {})
    contribution_matched_cfg = satd_cfg.get("contribution_matched", {})

    scoring_threshold = int(keyword_cfg.get("kmr_alpha", 1))
    normalized = dict(data)
    normalized.update(
        {
            "experiment_type": "foa",
            "foa_benchmark": True,
            "output_dir": output_dir,
            "run_id": run_id,
            "seed": experiment.get("seed", 42),
            "device": experiment.get("device", "cuda"),
            "limit_samples": experiment.get("limit_samples"),
            "source_image_dir": data_cfg.get("source_image_dir", ""),
            "target_image_dir": data_cfg.get("target_image_dir", ""),
            "keywords_json": data_cfg.get("keywords_json", ""),
            "pairs_csv": data_cfg.get("pairs_csv", ""),
            "save_adv_images": outputs_cfg.get("save_adv_images", True),
            "pairing": {
                "mode": "index_aligned",
                "source_extensions": [".jpg", ".jpeg", ".png", ".JPEG"],
                "target_extensions": [".jpg", ".jpeg", ".png", ".JPEG"],
            },
            "attack_backbone": attack_backbone,
            "fallback_attack_backbone": fallback_attack_backbone,
            "surrogates": {
                "ensemble_enabled": surrogates_cfg.get("ensemble_enabled", True),
                "aggregation": surrogates_cfg.get("aggregation", ensemble_cfg.get("mode", "mean")),
                "models": [
                    {
                        **model,
                        "name": model.get("name", model.get("model_name", "")),
                        "model_name": model.get("model_name", model.get("name", "")),
                        "init_weight": model.get("init_weight", model.get("weight", 1.0)),
                        "input_size": data_cfg.get("image_size", 224),
                    }
                    for model in surrogates_cfg.get("models", [])
                ],
            },
            "surrogate_init_weights": {
                model.get("name", model.get("model_name", "")): float(model.get("init_weight", model.get("weight", 1.0)))
                for model in surrogates_cfg.get("models", [])
                if model.get("enabled", True)
            },
            "ensemble": {
                "mode": ensemble_cfg.get("mode", surrogates_cfg.get("aggregation", "mean")),
                "normalize_weights": ensemble_cfg.get("normalize_weights", True),
                "dynamic": {
                    "enabled": ensemble_cfg.get("dynamic", {}).get("enabled", False),
                    "update_period": ensemble_cfg.get("dynamic", {}).get("update_period", 1),
                    "temperature": ensemble_cfg.get("dynamic", {}).get("temperature", 1.0),
                    "ema_momentum": ensemble_cfg.get("dynamic", {}).get("ema_momentum", 0.9),
                    "min_weight": ensemble_cfg.get("dynamic", {}).get("min_weight", 0.05),
                    "max_weight": ensemble_cfg.get("dynamic", {}).get("max_weight", 0.90),
                    "strategy": ensemble_cfg.get("dynamic", {}).get("strategy", "slow_learner_boost"),
                    "reference_loss": ensemble_cfg.get("dynamic", {}).get("reference_loss", "initial"),
                    "log_weights": ensemble_cfg.get("dynamic", {}).get("log_weights", True),
                },
            },
            "attack": {
                "epsilon": budget_cfg.get("epsilon", 16 / 255),
                "steps": budget_cfg.get("steps", 300),
                "alpha": budget_cfg.get("alpha", 1 / 255),
                "norm": budget_cfg.get("norm", "linf"),
                "clamp_min": budget_cfg.get("clamp_min", 0.0),
                "clamp_max": budget_cfg.get("clamp_max", 1.0),
                "lambda_g": satd_cfg.get("lambda_global", 1.0),
                "lambda_s": satd_cfg.get("lambda_stable", 0.5),
                "lambda_f": satd_cfg.get("lambda_fragile", 0.5),
                "lambda_d": satd_cfg.get("lambda_drop", satd_cfg.get("lambda_fragile", 0.5)),
                "lambda_c": satd_cfg.get("lambda_consistency", 0.0),
            },
            "attribution": {
                "mode": satd_cfg.get("contribution_mode", "feature_alignment_grad"),
                "stability_mode": satd_cfg.get("stability_mode", "representation_cosine_mean"),
                "version": satd_cfg.get("version", "v1"),
                "score_aggregation": satd_cfg.get("score_aggregation", "image_space_mean"),
                "mask_source": satd_cfg.get("mask_source", "ensemble"),
            },
            "stability": {
                "num_views": satd_cfg.get("stability_num_views", 4),
                "brightness": satd_cfg.get("brightness_strength", legacy_stability_cfg.get("brightness", 0.1)),
                "contrast": satd_cfg.get("contrast_strength", legacy_stability_cfg.get("contrast", 0.1)),
                "gaussian_noise_std": satd_cfg.get("gaussian_noise_std", legacy_stability_cfg.get("gaussian_noise_std", 0.01)),
                "blur_kernel": satd_cfg.get("blur_kernel", legacy_stability_cfg.get("blur_kernel", 3)),
                "blur_sigma": satd_cfg.get("blur_sigma", legacy_stability_cfg.get("blur_sigma", 0.5)),
                "augmentations": {
                    "brightness": augmentations_cfg.get("brightness", True),
                    "contrast": augmentations_cfg.get("contrast", True),
                    "gaussian_noise": augmentations_cfg.get("gaussian_noise", True),
                    "blur": augmentations_cfg.get("blur", False),
                    "crop": augmentations_cfg.get("crop", False),
                    "affine": augmentations_cfg.get("affine", False),
                    "translation": augmentations_cfg.get("translation", False),
                },
            },
            "mask": {
                "type": "binary" if satd_cfg.get("binary_mask", True) else "soft",
                "stable_coverage": satd_cfg.get("stable_coverage", 0.3),
                "fragile_coverage": satd_cfg.get("fragile_coverage", 0.3),
                "smoothing": {
                    "enabled": mask_smoothing_cfg.get("enabled", False),
                    "blur_kernel_size": mask_smoothing_cfg.get("blur_kernel_size", 7),
                    "blur_sigma": mask_smoothing_cfg.get("blur_sigma", 2.0),
                },
                "update": {
                    "mode": mask_update_cfg.get("mode", "static"),
                    "period": mask_update_cfg.get("period", 20),
                },
                "contribution_matched": {
                    "num_random_trials": contribution_matched_cfg.get("num_random_trials", 128),
                },
            },
            "variants": variants,
            "caption": {
                "prompt": caption_cfg.get("prompt", "Describe this image in one concise sentence."),
                "default_model": next(
                    (
                        model.get("name")
                        for model in caption_cfg.get("models", [])
                        if model.get("enabled", False)
                    ),
                    "qwen_vl_local",
                ),
                "allow_mock_benchmark": caption_cfg.get("allow_mock_benchmark", False),
                "existing_caption_file": caption_cfg.get("existing_caption_file", ""),
                "mock_caption_file": caption_cfg.get("mock_caption_file", ""),
                "blip_model_name": caption_cfg.get(
                    "blip_model_name", "Salesforce/blip-image-captioning-base"
                ),
                "blip_local_only": caption_cfg.get("blip_local_only", True),
                "qwen_vl_python": next(
                    (
                        model.get("python_path", "")
                        for model in caption_cfg.get("models", [])
                        if model.get("backend") == "qwen_vl_local" and model.get("enabled", False)
                    ),
                    "",
                ),
                "qwen_vl_local_path": next(
                    (
                        model.get("model_path", "")
                        for model in caption_cfg.get("models", [])
                        if model.get("backend") == "qwen_vl_local" and model.get("enabled", False)
                    ),
                    "",
                ),
                "llava_local_path": next(
                    (
                        model.get("model_path", "")
                        for model in caption_cfg.get("models", [])
                        if model.get("backend") == "llava_local" and model.get("enabled", False)
                    ),
                    "",
                ),
                "models": caption_cfg.get("models", []),
            },
            "scoring": {
                "keyword_success_mode": "hit_count_at_least",
                "keyword_success_threshold": scoring_threshold,
                "lowercase": True,
                "semantic_score_placeholder": None,
            },
            "semantic_judge_compat": semantic_cfg,
            "methods_compat": methods_cfg,
            "outputs_compat": outputs_cfg,
            "satd_raw": satd_cfg,
        }
    )
    return normalized


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML config into a plain dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping, got: {type(data).__name__}")
    if "experiment" in data and "data" in data:
        return _normalize_benchmark_config(data)
    return data


def ensure_keys(config: Dict[str, Any], keys: list[str], scope: str) -> None:
    """Raise a clear error when required keys are missing."""
    missing = [key for key in keys if key not in config]
    if missing:
        raise ValueError(f"Missing required keys in {scope}: {missing}")


def validate_experiment_type(config: Dict[str, Any], expected: str) -> None:
    """Check that the config matches the requested script mode."""
    actual = config.get("experiment_type")
    if actual != expected:
        raise ValueError(
            f"Expected experiment_type={expected!r}, got {actual!r}. "
            "Use the matching config file for this script."
        )


def resolve_path(base_config_path: str, value: str) -> Path:
    """Resolve relative config paths from the config file location."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(base_config_path).resolve().parent / path).resolve()
