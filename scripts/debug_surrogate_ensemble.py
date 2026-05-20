"""Debug surrogate ensemble loading, score aggregation, and dynamic weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from satd.attacks import collect_satd_v2_debug
from satd.config import load_config, validate_experiment_type
from satd.models import load_surrogate_ensemble
from satd.pairing import build_pairs_from_config
from satd.utils import choose_device, ensure_dir, save_yaml, set_seed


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

    requested = len([m for m in config.get("surrogates", {}).get("models", []) if m.get("enabled", True)])
    try:
        bundles, diagnostics = load_surrogate_ensemble(config, device)
        pairs_df = build_pairs_from_config({**config, "limit_samples": 1})
        row = next(pairs_df.itertuples(index=False))
        debug_payload = collect_satd_v2_debug(bundles, config, row, device)
        debug_payload["num_surrogates_requested"] = requested
        debug_payload["num_surrogates_enabled"] = len(bundles)
        debug_payload["per_surrogate_status"] = {
            item["surrogate_name"]: {
                "pretrained_loaded": item["pretrained_loaded"],
                "loader_type": item.get("loader_type"),
                "checkpoint_path": item["checkpoint_path"],
                "hf_model_id": item.get("hf_model_id", ""),
                "token_grad_supported": item["token_grad_supported"],
                "grad_shape": item.get("grad_shape"),
                "token_shape": item["token_shape"],
                "patch_grid": item["patch_grid"],
                "feature_shape": item["feature_shape"],
                "grad_norm_mean": item["grad_norm_mean"],
            }
            for item in diagnostics
        }
        debug_payload["score_map_shape"] = debug_payload["stable_map_shape"]
        stable_mask_shape = debug_payload.get("stable_mask_shape")
        total_pixels = 1
        if stable_mask_shape:
            for dim in stable_mask_shape:
                total_pixels *= dim
        overlap_ratio = float(debug_payload["stable_fragile_overlap"] / max(1, total_pixels))
        debug_payload["stable_fragile_overlap_ratio"] = overlap_ratio
        debug_payload["mean_ensemble_backward_success"] = debug_payload.pop("mean_ensemble_backward_ok")
        debug_payload["surrogate_diagnostics"] = diagnostics
        debug_payload["fallback_triggered"] = debug_payload.get("fallback_triggered", False)
        debug_payload["success"] = True
    except Exception as exc:
        debug_payload = {
            "success": False,
            "num_surrogates_requested": requested,
            "num_surrogates_enabled": 0,
            "surrogate_names": [m.get("name", "") for m in config.get("surrogates", {}).get("models", []) if m.get("enabled", True)],
            "error_message": f"{type(exc).__name__}: {exc}",
        }

    debug_path = output_dir / "surrogate_ensemble_debug.json"
    with debug_path.open("w", encoding="utf-8") as handle:
        json.dump(debug_payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps({"debug_path": str(debug_path), **debug_payload}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
