"""Debug ViT-g-14 loader attempts without running the full attack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from satd.config import load_config, validate_experiment_type
from satd.models import diagnose_surrogate, load_single_attack_backbone
from satd.utils import choose_device, ensure_dir, save_yaml, set_seed


def _memory_allocated(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    try:
        return int(torch.cuda.memory_allocated(device))
    except Exception:
        return 0


def _vitg14_cfg(config: dict) -> dict:
    for model_cfg in config.get("surrogates", {}).get("models", []):
        if model_cfg.get("name") == "clip_vitg14_laion":
            merged = dict(model_cfg)
            merged.setdefault("input_size", config["attack_backbone"]["input_size"])
            merged.setdefault("freeze_weights", True)
            return merged
    raise ValueError("Could not find surrogate config for clip_vitg14_laion")


def _sample_safetensor_keys(snapshot_dir: Path) -> list[str]:
    model_path = snapshot_dir / "model.safetensors"
    if not model_path.exists():
        return []
    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
    return keys[:30]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    validate_experiment_type(config, "foa")
    set_seed(config["seed"])

    output_dir = ensure_dir(config["output_dir"])
    save_yaml(config, output_dir / "config_used.yaml")
    device = choose_device(config["device"])

    model_cfg = _vitg14_cfg(config)
    payload = {
        "model_name": model_cfg.get("model_name"),
        "pretrained_source": model_cfg.get("pretrained_source", "local_openclip_checkpoint"),
        "hf_model_id": model_cfg.get("hf_model_id", ""),
        "local_files_only": bool(model_cfg.get("local_files_only", False)),
        "checkpoint_exists": False,
        "cache_exists": False,
        "load_success": False,
        "pretrained_loaded": False,
        "load_error": "",
        "feature_shape": None,
        "token_shape": None,
        "patch_grid": None,
        "grad_shape": None,
        "grad_norm_mean": None,
        "token_grad_supported": False,
        "memory_allocated_before": _memory_allocated(device),
        "memory_allocated_after": None,
    }

    snapshot_dir = Path("/home/gpuadmin/.cache/huggingface/hub/models--laion--CLIP-ViT-G-14-laion2B-s12B-b42K/snapshots/4b0305adc6802b2632e11cbe6606a9bdd43d35c9")
    payload["cache_exists"] = snapshot_dir.exists()
    payload["checkpoint_exists"] = (snapshot_dir / "model.safetensors").exists()

    try:
        bundle, diag = diagnose_surrogate(model_cfg, device)
        if bundle is None:
            raise RuntimeError(diag["error_message"])
        payload.update(
            {
                "load_success": True,
                "pretrained_loaded": bool(diag["pretrained_loaded"]),
                "feature_shape": diag["feature_shape"],
                "token_shape": diag["token_shape"],
                "patch_grid": diag["patch_grid"],
                "grad_shape": diag["grad_shape"],
                "grad_norm_mean": diag["grad_norm_mean"],
                "token_grad_supported": bool(diag["token_grad_supported"]),
                "checkpoint_path": diag["checkpoint_path"],
            }
        )
    except RuntimeError as exc:
        payload["load_error"] = f"{type(exc).__name__}: {exc}"
        payload["open_clip_hf_hub_success"] = False
        payload["safetensor_key_sample"] = _sample_safetensor_keys(snapshot_dir)

        candidate_cfg = dict(model_cfg)
        candidate_cfg["type"] = "hf_clip_model"
        candidate_cfg["pretrained_source"] = "hf_clip_model"
        candidate_cfg["hf_model_id"] = str(snapshot_dir)
        try:
            bundle, diag = diagnose_surrogate(candidate_cfg, device)
            payload["candidate_loader_type"] = "hf_clip_model"
            payload["candidate_load_success"] = bundle is not None
            payload["candidate_error"] = diag.get("error_message", "")
            payload["candidate_feature_shape"] = diag.get("feature_shape")
            payload["candidate_token_shape"] = diag.get("token_shape")
            payload["candidate_patch_grid"] = diag.get("patch_grid")
            payload["candidate_grad_shape"] = diag.get("grad_shape")
            payload["candidate_grad_norm_mean"] = diag.get("grad_norm_mean")
            payload["candidate_token_grad_supported"] = diag.get("token_grad_supported")
        except torch.cuda.OutOfMemoryError as oom:
            payload["candidate_loader_type"] = "hf_clip_model"
            payload["candidate_load_success"] = True
            payload["forward_success"] = False
            payload["error_type"] = "OOM"
            payload["candidate_error"] = f"{type(oom).__name__}: {oom}"
        except Exception as inner_exc:
            payload["candidate_loader_type"] = "hf_clip_model"
            payload["candidate_load_success"] = False
            payload["candidate_error"] = f"{type(inner_exc).__name__}: {inner_exc}"

    payload["memory_allocated_after"] = _memory_allocated(device)
    debug_path = output_dir / "vitg14_loader_debug.json"
    with debug_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps({"debug_path": str(debug_path), **payload}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
