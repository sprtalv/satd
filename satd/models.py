"""Model loading for attack backbones, surrogate ensembles, and proxy victims."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Callable, Dict, Optional

import open_clip
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel
from torchvision import transforms


@dataclass
class AttackBackboneBundle:
    """Container for a single surrogate / attack backbone."""

    name: str
    model: torch.nn.Module
    preprocess_pil: Callable[[Image.Image], torch.Tensor]
    tensor_preprocess_fn: Callable[[torch.Tensor], torch.Tensor]
    feature_fn: Callable[[torch.Tensor], torch.Tensor]
    hook_module: Optional[torch.nn.Module]
    intermediate_forward_fn: Optional[Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]
    patch_size: int
    patch_grid: int
    backbone_type: str
    backbone_name: str
    hook_layer: int
    pretrained_loaded: bool
    checkpoint_path: str
    token_grad_supported: bool
    input_size: int
    feature_dim: int
    token_dim: int
    pretrained_source: str = "local_openclip_checkpoint"
    hf_model_id: str = ""
    local_files_only: bool = False
    pretrained_audit: Optional[Dict[str, object]] = None


def _build_open_clip_preprocess(image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


def _build_tensor_preprocess(image_size: int, mean: tuple[float, ...], std: tuple[float, ...]) -> Callable[[torch.Tensor], torch.Tensor]:
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)

    def preprocess(x: torch.Tensor) -> torch.Tensor:
        resized = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
        mean_local = mean_tensor.to(device=resized.device, dtype=resized.dtype)
        std_local = std_tensor.to(device=resized.device, dtype=resized.dtype)
        return (resized - mean_local) / std_local

    return preprocess


def _resolve_pretrained(cfg_model: Dict) -> tuple[Optional[str], Optional[Path]]:
    pretrained = cfg_model.get("pretrained")
    checkpoint_path = None
    pretrained_tag = None
    if isinstance(pretrained, str):
        if pretrained.lower() in {"", "none", "null"}:
            pretrained_tag = None
        else:
            candidate = Path(pretrained)
            if candidate.is_file():
                checkpoint_path = candidate
            else:
                raise FileNotFoundError(
                    f"Configured pretrained checkpoint does not exist for surrogate={cfg_model.get('name')}: {pretrained}"
                )
    elif pretrained is not None:
        pretrained_tag = pretrained
    return pretrained_tag, checkpoint_path


def _build_processor_preprocess(processor: CLIPImageProcessor, image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    mean = tuple(processor.image_mean) if processor.image_mean is not None else (0.48145466, 0.4578275, 0.40821073)
    std = tuple(processor.image_std) if processor.image_std is not None else (0.26862954, 0.26130258, 0.27577711)
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def _param_stats_for_keys(model: torch.nn.Module, candidate_keys: list[str]) -> Dict[str, Dict[str, float]]:
    state = model.state_dict()
    stats: Dict[str, Dict[str, float]] = {}
    for key in candidate_keys:
        tensor = state.get(key)
        if tensor is None or not torch.is_tensor(tensor) or tensor.numel() == 0:
            continue
        t = tensor.detach().float()
        stats[key] = {
            "mean": float(t.mean().item()),
            "std": float(t.std(unbiased=False).item()),
            "abs_mean": float(t.abs().mean().item()),
        }
    return stats


def _load_local_openclip_checkpoint_strict(model: torch.nn.Module, checkpoint_path: Path, surrogate_name: str) -> Dict[str, object]:
    load_format = "unknown"
    try:
        scripted = torch.jit.load(str(checkpoint_path), map_location="cpu")
        state_dict = scripted.state_dict()
        load_format = "jit"
    except Exception:
        loaded_obj = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        state_dict = loaded_obj.state_dict() if hasattr(loaded_obj, "state_dict") else loaded_obj
        load_format = "state_dict"
    if not isinstance(state_dict, dict):
        raise RuntimeError(
            f"Unsupported checkpoint object for surrogate={surrogate_name}: expected a state_dict-compatible object."
        )
    state_dict = dict(state_dict)
    for metadata_key in ("input_resolution", "context_length", "vocab_size"):
        state_dict.pop(metadata_key, None)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(
            f"Missing keys while loading checkpoint for surrogate={surrogate_name}: {incompatible.missing_keys[:8]}"
        )
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected keys while loading checkpoint for surrogate={surrogate_name}: {incompatible.unexpected_keys[:8]}"
        )
    key_candidates = [
        "visual.proj",
        "visual.conv1.weight",
        "visual.class_embedding",
        "visual.transformer.resblocks.0.attn.in_proj_weight",
        "visual.transformer.resblocks.0.mlp.c_fc.weight",
        "visual.transformer.resblocks.11.mlp.c_fc.weight",
    ]
    param_stats = _param_stats_for_keys(model, key_candidates)
    stds = [item["std"] for item in param_stats.values()]
    suspicious_random_init = bool(stds) and all(0.010 <= value <= 0.040 for value in stds)
    if suspicious_random_init:
        logging.warning(
            "Parameter std heuristic looks initialization-like for surrogate=%s checkpoint=%s",
            surrogate_name,
            str(checkpoint_path),
        )
    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_exists": checkpoint_path.exists(),
        "checkpoint_size_bytes": int(checkpoint_path.stat().st_size) if checkpoint_path.exists() else 0,
        "load_format": load_format,
        "load_result": "success",
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "param_stats": param_stats,
        "suspicious_random_init_by_std_heuristic": suspicious_random_init,
    }


def _perfect_square_tokens(num_tokens: int) -> bool:
    grid = int(num_tokens**0.5)
    return grid * grid == num_tokens


def _patch_tokens_from_layer_tokens_local(layer_tokens: torch.Tensor) -> torch.Tensor:
    num_tokens = layer_tokens.shape[1]
    if _perfect_square_tokens(num_tokens):
        return layer_tokens
    if num_tokens > 1 and _perfect_square_tokens(num_tokens - 1):
        return layer_tokens[:, 1:, :]
    raise ValueError(f"Unsupported token layout for patch-token slicing: shape={tuple(layer_tokens.shape)}")


def _check_token_grad(bundle: AttackBackboneBundle, device: torch.device) -> Dict[str, object]:
    result = {
        "surrogate_name": bundle.name,
        "model_name": bundle.backbone_name,
        "checkpoint_path": bundle.checkpoint_path,
        "checkpoint_exists": bool(bundle.checkpoint_path and Path(bundle.checkpoint_path).exists()),
        "pretrained_loaded": bool(bundle.pretrained_loaded),
        "token_grad_supported": False,
        "feature_shape": None,
        "token_shape": None,
        "grad_shape": None,
        "grad_norm_mean": None,
        "error_message": "",
    }
    try:
        x = torch.randn(1, 3, bundle.input_size, bundle.input_size, device=device, requires_grad=True)
        x_target = torch.randn_like(x)
        with torch.no_grad():
            target_feature = bundle.feature_fn(x_target)
        image_features, layer_tokens = bundle.intermediate_forward_fn(x)
        loss = (1.0 - torch.sum(F.normalize(image_features, dim=-1) * F.normalize(target_feature, dim=-1), dim=-1)).mean()
        grads = torch.autograd.grad(loss, layer_tokens, retain_graph=False, allow_unused=True)[0]
        if grads is None:
            raise RuntimeError("autograd returned None for layer token gradients")
        patch_tokens = _patch_tokens_from_layer_tokens_local(layer_tokens)
        patch_grads = _patch_tokens_from_layer_tokens_local(grads)
        grad_norm_mean = patch_grads.norm(p=2, dim=-1).mean().item()
        if grad_norm_mean <= 0 or not torch.isfinite(torch.tensor(grad_norm_mean)):
            raise RuntimeError(f"non-positive or non-finite grad_norm_mean={grad_norm_mean}")
        result.update(
            {
                "token_grad_supported": True,
                "feature_shape": list(image_features.shape),
                "token_shape": list(patch_tokens.shape),
                "grad_shape": list(patch_grads.shape),
                "grad_norm_mean": float(grad_norm_mean),
                "error_message": "",
            }
        )
    except Exception as exc:
        result["error_message"] = f"{type(exc).__name__}: {exc}"
    return result


def load_single_attack_backbone(cfg_model: Dict, device: torch.device) -> AttackBackboneBundle:
    """Load a single surrogate backbone with strict pretrained checks."""
    backbone_type = cfg_model["type"]
    model_name = cfg_model["model_name"]
    surrogate_name = cfg_model.get("name", model_name)
    input_size = int(cfg_model.get("input_size", 224))
    hook_layer = int(cfg_model.get("hook_layer", -3))
    freeze_weights = bool(cfg_model.get("freeze_weights", True))
    pretrained_source = cfg_model.get("pretrained_source", "local_openclip_checkpoint")
    hf_model_id = cfg_model.get("hf_model_id", "")
    explicit_model_path = cfg_model.get("model_path", "")
    local_files_only = bool(cfg_model.get("local_files_only", False))

    pretrained_tag, checkpoint_path = _resolve_pretrained(cfg_model)
    pretrained_audit: Dict[str, object] = {
        "surrogate_name": surrogate_name,
        "loader_type": backbone_type,
        "model_name": model_name,
        "pretrained_source": pretrained_source,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else str(pretrained_tag),
        "checkpoint_exists": bool(checkpoint_path.exists()) if checkpoint_path is not None else bool(pretrained_tag),
        "checkpoint_size_bytes": int(checkpoint_path.stat().st_size) if checkpoint_path is not None and checkpoint_path.exists() else None,
        "load_result": "not_attempted",
        "missing_keys": [],
        "unexpected_keys": [],
        "param_stats": {},
        "suspicious_random_init_by_std_heuristic": False,
    }

    if backbone_type == "open_clip_vit":
        if pretrained_source == "hf_hub":
            if not hf_model_id:
                raise ValueError(f"hf_hub pretrained_source requires hf_model_id for surrogate={surrogate_name}")
            hf_ref = f"hf-hub:{hf_model_id}"
            cache_dir = str(Path.home() / ".cache" / "huggingface" / "hub")
            if local_files_only:
                import os
                from huggingface_hub import constants as hf_constants
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                hf_constants.HF_HUB_OFFLINE = True
            model, preprocess = open_clip.create_model_from_pretrained(
                hf_ref,
                device=device,
                return_transform=True,
                cache_dir=cache_dir,
            )
            pretrained_loaded = True
        else:
            model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained_tag)
            preprocess = _build_open_clip_preprocess(input_size)
            pretrained_loaded = pretrained_tag is not None
            if checkpoint_path is not None:
                ckpt_audit = _load_local_openclip_checkpoint_strict(model, checkpoint_path, surrogate_name)
                pretrained_audit.update(ckpt_audit)
                pretrained_loaded = True
            elif pretrained_tag is not None:
                pretrained_audit["load_result"] = f"open_clip_pretrained_tag:{pretrained_tag}"
        if not pretrained_loaded:
            raise RuntimeError(
                f"Refusing to use random initialization for enabled surrogate={surrogate_name} model={model_name}."
            )
        model = model.to(device).eval()
        if freeze_weights:
            for parameter in model.parameters():
                parameter.requires_grad_(False)

        visual = model.visual
        blocks = visual.transformer.resblocks
        hook_module = blocks[hook_layer]
        if pretrained_source != "hf_hub":
            preprocess = _build_open_clip_preprocess(input_size)
        tensor_preprocess = _build_tensor_preprocess(input_size, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        layer_index_resolved = hook_layer if hook_layer >= 0 else len(blocks) + hook_layer

        def feature_fn(x: torch.Tensor) -> torch.Tensor:
            return F.normalize(model.encode_image(x), dim=-1)

        def intermediate_forward_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            tokens = visual._embeds(x)
            layer_tokens = None
            for block_index, block in enumerate(blocks):
                tokens = block(tokens)
                if block_index == layer_index_resolved:
                    layer_tokens = tokens
                    if layer_tokens.requires_grad:
                        layer_tokens.retain_grad()
            if layer_tokens is None:
                raise RuntimeError(
                    f"Failed to capture patch tokens at layer index {hook_layer} "
                    f"(resolved to {layer_index_resolved}) for backbone {model_name}."
                )
            pooled, _ = visual._pool(tokens)
            if visual.proj is not None:
                pooled = pooled @ visual.proj
            image_features = F.normalize(pooled, dim=-1)
            return image_features, layer_tokens

        patch_size = int(visual.patch_size[0] if isinstance(visual.patch_size, tuple) else visual.patch_size)
        patch_grid = input_size // patch_size
        with torch.no_grad():
            dummy = torch.randn(1, 3, input_size, input_size, device=device)
            feature_dim = int(feature_fn(dummy).shape[-1])
            token_dim = int(intermediate_forward_fn(dummy)[1][:, 1:, :].shape[-1])
        bundle = AttackBackboneBundle(
            name=surrogate_name,
            model=model,
            preprocess_pil=preprocess,
            tensor_preprocess_fn=tensor_preprocess,
            feature_fn=feature_fn,
            hook_module=hook_module,
            intermediate_forward_fn=intermediate_forward_fn,
            patch_size=patch_size,
            patch_grid=patch_grid,
            backbone_type=backbone_type,
            backbone_name=model_name,
            hook_layer=hook_layer,
            pretrained_loaded=True,
            checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else str(pretrained_tag),
            token_grad_supported=False,
            input_size=input_size,
            feature_dim=feature_dim,
            token_dim=token_dim,
            pretrained_source=pretrained_source,
            hf_model_id=hf_model_id,
            local_files_only=local_files_only,
            pretrained_audit=pretrained_audit,
        )
        diag = _check_token_grad(bundle, device)
        bundle.token_grad_supported = bool(diag["token_grad_supported"])
        if not bundle.token_grad_supported:
            raise RuntimeError(
                f"Token gradients are unavailable for enabled surrogate={surrogate_name}: {diag['error_message']}"
            )
        return bundle

    if backbone_type == "hf_clip_model":
        if not hf_model_id:
            raise ValueError(f"hf_clip_model requires hf_model_id for surrogate={surrogate_name}")
        model_path = explicit_model_path or hf_model_id
        model = CLIPModel.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            use_safetensors=True,
        ).to(device).eval()
        if freeze_weights:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=local_files_only)
        mean = tuple(processor.image_mean) if processor.image_mean is not None else (0.48145466, 0.4578275, 0.40821073)
        std = tuple(processor.image_std) if processor.image_std is not None else (0.26862954, 0.26130258, 0.27577711)
        vision_model = model.vision_model
        encoder_layers = list(vision_model.encoder.layers)
        layer_index_resolved = hook_layer if hook_layer >= 0 else len(encoder_layers) + hook_layer

        def feature_fn(x: torch.Tensor) -> torch.Tensor:
            image_features = model.get_image_features(pixel_values=x)
            return F.normalize(image_features, dim=-1)

        def intermediate_forward_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            hidden_states = vision_model.embeddings(x)
            hidden_states = vision_model.pre_layrnorm(hidden_states)
            layer_tokens = None
            for block_index, encoder_layer in enumerate(encoder_layers):
                layer_outputs = encoder_layer(hidden_states, None, None, output_attentions=False)
                hidden_states = layer_outputs[0]
                if block_index == layer_index_resolved:
                    layer_tokens = hidden_states
                    if layer_tokens.requires_grad:
                        layer_tokens.retain_grad()
            if layer_tokens is None:
                raise RuntimeError(
                    f"Failed to capture layer tokens at layer index {hook_layer} "
                    f"(resolved to {layer_index_resolved}) for surrogate={surrogate_name}."
                )
            pooled_output = vision_model.post_layernorm(hidden_states[:, 0, :])
            image_features = F.normalize(model.visual_projection(pooled_output), dim=-1)
            return image_features, layer_tokens

        patch_size = int(getattr(vision_model.embeddings.patch_embedding, "kernel_size", (14, 14))[0])
        patch_grid = input_size // patch_size
        tensor_preprocess = _build_tensor_preprocess(input_size, mean, std)
        with torch.no_grad():
            dummy = torch.randn(1, 3, input_size, input_size, device=device)
            feature_dim = int(feature_fn(tensor_preprocess(dummy)).shape[-1])
            token_dim = int(_patch_tokens_from_layer_tokens_local(intermediate_forward_fn(tensor_preprocess(dummy))[1]).shape[-1])
        bundle = AttackBackboneBundle(
            name=surrogate_name,
            model=model,
            preprocess_pil=_build_processor_preprocess(processor, input_size),
            tensor_preprocess_fn=tensor_preprocess,
            feature_fn=feature_fn,
            hook_module=encoder_layers[hook_layer],
            intermediate_forward_fn=intermediate_forward_fn,
            patch_size=patch_size,
            patch_grid=patch_grid,
            backbone_type=backbone_type,
            backbone_name=model_name,
            hook_layer=hook_layer,
            pretrained_loaded=True,
            checkpoint_path=str(model_path),
            token_grad_supported=False,
            input_size=input_size,
            feature_dim=feature_dim,
            token_dim=token_dim,
            pretrained_source="hf_clip_model",
            hf_model_id=hf_model_id,
            local_files_only=local_files_only,
            pretrained_audit={
                "surrogate_name": surrogate_name,
                "loader_type": backbone_type,
                "model_name": model_name,
                "pretrained_source": "hf_clip_model",
                "checkpoint_path": str(model_path),
                "checkpoint_exists": True,
                "checkpoint_size_bytes": None,
                "load_result": "hf_clip_model_from_pretrained_success",
                "missing_keys": [],
                "unexpected_keys": [],
                "param_stats": _param_stats_for_keys(
                    model,
                    [
                        "vision_model.embeddings.patch_embedding.weight",
                        "vision_model.encoder.layers.0.self_attn.q_proj.weight",
                        "visual_projection.weight",
                    ],
                ),
                "suspicious_random_init_by_std_heuristic": False,
            },
        )
        diag = _check_token_grad(bundle, device)
        bundle.token_grad_supported = bool(diag["token_grad_supported"])
        if not bundle.token_grad_supported:
            raise RuntimeError(
                f"Token gradients are unavailable for enabled surrogate={surrogate_name}: {diag['error_message']}"
            )
        return bundle

    if backbone_type == "timm_vit":
        pretrained = cfg_model.get("pretrained", False)
        if not pretrained:
            raise RuntimeError(
                f"Refusing to load timm surrogate={surrogate_name} without pretrained weights."
            )
        model = timm.create_model(model_name, pretrained=pretrained).to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        preprocess = transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
            ]
        )

        def feature_fn(x: torch.Tensor) -> torch.Tensor:
            features = model.forward_features(x)
            if features.ndim == 3:
                features = features[:, 0]
            return F.normalize(features, dim=-1)

        def intermediate_forward_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            blocks = list(model.blocks)
            layer_index_resolved = hook_layer if hook_layer >= 0 else len(blocks) + hook_layer
            tokens = model.patch_embed(x)
            tokens = model._pos_embed(tokens)
            tokens = model.patch_drop(tokens)
            tokens = model.norm_pre(tokens)
            layer_tokens = None
            for block_index, block in enumerate(blocks):
                tokens = block(tokens)
                if block_index == layer_index_resolved:
                    layer_tokens = tokens
                    if layer_tokens.requires_grad:
                        layer_tokens.retain_grad()
            if layer_tokens is None:
                raise RuntimeError(
                    f"Failed to capture patch tokens at layer index {hook_layer} "
                    f"(resolved to {layer_index_resolved}) for backbone {model_name}."
                )
            tokens = model.norm(tokens)
            image_features = F.normalize(tokens[:, 0], dim=-1)
            return image_features, layer_tokens

        patch_size = getattr(model.patch_embed, "patch_size", 16)
        if isinstance(patch_size, tuple):
            patch_size = patch_size[0]
        patch_grid = input_size // int(patch_size)
        tensor_preprocess = _build_tensor_preprocess(input_size, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        with torch.no_grad():
            dummy = torch.randn(1, 3, input_size, input_size, device=device)
            feature_dim = int(feature_fn(dummy).shape[-1])
            token_dim = int(intermediate_forward_fn(dummy)[1][:, 1:, :].shape[-1])
        bundle = AttackBackboneBundle(
            name=surrogate_name,
            model=model,
            preprocess_pil=preprocess,
            tensor_preprocess_fn=tensor_preprocess,
            feature_fn=feature_fn,
            hook_module=None,
            intermediate_forward_fn=intermediate_forward_fn,
            patch_size=int(patch_size),
            patch_grid=patch_grid,
            backbone_type=backbone_type,
            backbone_name=model_name,
            hook_layer=hook_layer,
            pretrained_loaded=True,
            checkpoint_path="timm_pretrained",
            token_grad_supported=False,
            input_size=input_size,
            feature_dim=feature_dim,
            token_dim=token_dim,
            pretrained_source="timm_pretrained",
            hf_model_id="",
            local_files_only=False,
            pretrained_audit={
                "surrogate_name": surrogate_name,
                "loader_type": backbone_type,
                "model_name": model_name,
                "pretrained_source": "timm_pretrained",
                "checkpoint_path": "timm_pretrained",
                "checkpoint_exists": True,
                "checkpoint_size_bytes": None,
                "load_result": "timm_pretrained_success",
                "missing_keys": [],
                "unexpected_keys": [],
                "param_stats": {},
                "suspicious_random_init_by_std_heuristic": False,
            },
        )
        diag = _check_token_grad(bundle, device)
        bundle.token_grad_supported = bool(diag["token_grad_supported"])
        if not bundle.token_grad_supported:
            raise RuntimeError(
                f"Token gradients are unavailable for enabled surrogate={surrogate_name}: {diag['error_message']}"
            )
        return bundle

    raise ValueError(f"Unsupported attack backbone type: {backbone_type}")


def diagnose_surrogate(cfg_model: Dict, device: torch.device) -> tuple[Optional[AttackBackboneBundle], Dict[str, object]]:
    """Load and diagnose one surrogate, but return structured failure instead of silent fallback."""
    try:
        bundle = load_single_attack_backbone(cfg_model, device)
        diag = _check_token_grad(bundle, device)
        diag.update(
            {
                "surrogate_name": bundle.name,
                "model_name": bundle.backbone_name,
                "checkpoint_path": bundle.checkpoint_path,
                "checkpoint_exists": bool(bundle.checkpoint_path and Path(bundle.checkpoint_path).exists())
                if bundle.checkpoint_path not in {"openai", "laion2b_s12b_b42k", "timm_pretrained"}
                else True,
                "pretrained_loaded": bundle.pretrained_loaded,
                "token_grad_supported": bundle.token_grad_supported,
                "patch_grid": None if diag["token_shape"] is None else int(diag["token_shape"][1] ** 0.5),
                "loader_type": bundle.backbone_type,
                "feature_dim": bundle.feature_dim,
                "token_dim": bundle.token_dim,
                "pretrained_source": bundle.pretrained_source,
                "hf_model_id": bundle.hf_model_id,
                "local_files_only": bundle.local_files_only,
                "pretrained_audit": bundle.pretrained_audit or {},
            }
        )
        return bundle, diag
    except Exception as exc:
        diag = {
            "surrogate_name": cfg_model.get("name", cfg_model.get("model_name", "unknown")),
            "model_name": cfg_model.get("model_name", ""),
            "checkpoint_path": str(cfg_model.get("pretrained", "")),
            "checkpoint_exists": Path(str(cfg_model.get("pretrained", ""))).exists()
            if isinstance(cfg_model.get("pretrained"), str) and str(cfg_model.get("pretrained")) not in {"", "openai", "laion2b_s12b_b42k"}
            else False,
            "pretrained_loaded": False,
            "token_grad_supported": False,
            "feature_shape": None,
            "token_shape": None,
            "grad_shape": None,
            "grad_norm_mean": None,
            "patch_grid": None,
            "pretrained_source": cfg_model.get("pretrained_source", ""),
            "hf_model_id": cfg_model.get("hf_model_id", ""),
            "local_files_only": bool(cfg_model.get("local_files_only", False)),
            "error_message": f"{type(exc).__name__}: {exc}",
        }
        return None, diag


def load_surrogate_ensemble(config: Dict, device: torch.device) -> tuple[list[AttackBackboneBundle], list[Dict[str, object]]]:
    """Load every enabled surrogate and return bundles plus diagnostic records."""
    models_cfg = config.get("surrogates", {}).get("models", [])
    if not models_cfg:
        attack_backbone_cfg = dict(config["attack_backbone"])
        attack_backbone_cfg.setdefault("name", attack_backbone_cfg["model_name"])
        models_cfg = [attack_backbone_cfg]

    bundles: list[AttackBackboneBundle] = []
    diagnostics: list[Dict[str, object]] = []
    for model_cfg in models_cfg:
        if not model_cfg.get("enabled", True):
            continue
        merged_cfg = dict(model_cfg)
        merged_cfg.setdefault("input_size", config["attack_backbone"]["input_size"])
        merged_cfg.setdefault("freeze_weights", True)
        bundle, diag = diagnose_surrogate(merged_cfg, device)
        diagnostics.append(diag)
        if bundle is None:
            raise RuntimeError(
                f"Enabled surrogate failed to load or diagnose: {diag['surrogate_name']} | {diag['error_message']}"
            )
        bundles.append(bundle)
    if not bundles:
        raise RuntimeError("No enabled surrogates were successfully loaded.")
    return bundles, diagnostics


def load_attack_backbone(config: Dict, device: torch.device) -> AttackBackboneBundle:
    """Backward-compatible single-backbone loader."""
    attack_backbone_cfg = dict(config["attack_backbone"])
    attack_backbone_cfg.setdefault("name", attack_backbone_cfg["model_name"])
    attack_backbone_cfg.setdefault("input_size", config["attack_backbone"]["input_size"])
    return load_single_attack_backbone(attack_backbone_cfg, device)


def load_proxy_victims(model_names: list[str], device: torch.device) -> Dict[str, torch.nn.Module]:
    victims = {}
    for name in model_names:
        victims[name] = timm.create_model(name, pretrained=True).to(device).eval()
    return victims


__all__ = [
    "AttackBackboneBundle",
    "diagnose_surrogate",
    "load_attack_backbone",
    "load_proxy_victims",
    "load_single_attack_backbone",
    "load_surrogate_ensemble",
]
