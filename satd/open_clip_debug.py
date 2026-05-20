"""Debug utilities for validating open_clip token-gradient attribution."""

from __future__ import annotations

import argparse
from pathlib import Path

from satd.attacks import _pil_to_batch, check_open_clip_token_gradient
from satd.config import load_config, validate_experiment_type
from satd.data import load_rgb_image
from satd.models import load_attack_backbone
from satd.pairing import build_pairs_from_config
from satd.utils import choose_device, save_json, set_seed


def run_open_clip_debug_entry() -> None:
    """CLI entry for single-pair open_clip token-gradient graph debug."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    validate_experiment_type(config, "foa")
    set_seed(config["seed"])
    device = choose_device(config["device"])

    if config["attack_backbone"]["type"] != "open_clip_vit":
        raise ValueError(
            "debug_open_clip_token_grad.py requires attack_backbone.type=open_clip_vit in the config."
        )

    bundle = load_attack_backbone(config, device)
    pairs_df = build_pairs_from_config(config)
    if pairs_df.empty:
        raise ValueError("No FOA pairs available for open_clip debug.")
    row = pairs_df.iloc[0]
    source_tensor = _pil_to_batch(load_rgb_image(row["source_image_path"]), bundle.preprocess_pil, device)
    target_tensor = _pil_to_batch(load_rgb_image(row["target_image_path"]), bundle.preprocess_pil, device)

    check = check_open_clip_token_gradient(bundle, source_tensor, target_tensor)
    debug_payload = {
        "sample_id": int(row["sample_id"]),
        "source_image_path": row["source_image_path"],
        "target_image_path": row["target_image_path"],
        "attack_backbone_name": bundle.backbone_name,
        **check,
    }
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(debug_payload, output_dir / "token_attr_debug.json")
    if not check["success"]:
        raise RuntimeError(
            "OpenCLIP token-gradient graph check failed. "
            f"See {output_dir / 'token_attr_debug.json'} for details."
        )

