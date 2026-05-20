"""Helpers for consolidating benchmark outputs into a single manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def build_manifest(output_dir: str | Path, keyword_scores: pd.DataFrame, config: Dict) -> pd.DataFrame:
    """Create a manifest table that joins scoring rows with attack metadata."""
    output_dir = Path(output_dir)
    attack_path = output_dir / "attack_metadata.csv"
    attack_df = pd.read_csv(attack_path) if attack_path.exists() else pd.DataFrame()

    merged = keyword_scores.copy()
    if not attack_df.empty:
        join_columns = [column for column in ["sample_id", "variant", "adv_image_path"] if column in attack_df.columns]
        if join_columns:
            dedup_attack = attack_df.drop_duplicates(subset=join_columns)
            merged = merged.merge(
                dedup_attack[
                    [
                        column
                        for column in [
                            "sample_id",
                            "variant",
                            "adv_image_path",
                            "contribution_mode",
                            "fallback_triggered",
                            "epsilon",
                            "alpha",
                            "num_steps",
                        ]
                        if column in dedup_attack.columns
                    ]
                ],
                on=join_columns,
                how="left",
            )

    run_id = config.get("run_id", Path(config.get("output_dir", output_dir)).name)
    surrogate_models = ""
    if config.get("foa_benchmark"):
        names = []
        for model in config.get("surrogates", {}).get("models", []):
            if model.get("enabled", True):
                names.append(str(model.get("name", "")))
        surrogate_models = ",".join(item for item in names if item)
    else:
        surrogate_models = str(config.get("attack_backbone", {}).get("model_name", ""))

    caption_root = output_dir / "captions"
    rows = []
    for row in merged.itertuples(index=False):
        caption_model = getattr(row, "blackbox_model_name", "")
        caption_path = getattr(row, "caption_path", "")
        target_caption_path = ""
        if caption_model:
            candidate = caption_root / str(caption_model) / "target_clean" / f"{int(row.sample_id):05d}.txt"
            if candidate.exists():
                target_caption_path = str(candidate)
        rows.append(
            {
                "sample_id": int(row.sample_id),
                "method": getattr(row, "method", "satd"),
                "variant": getattr(row, "variant", ""),
                "source_image_path": getattr(row, "source_image_path", ""),
                "target_image_path": getattr(row, "target_image_path", ""),
                "adv_image_path": getattr(row, "adv_image_path", ""),
                "caption_model": caption_model,
                "caption_path": caption_path,
                "target_caption_path": target_caption_path,
                "semantic_judge_model": getattr(row, "semantic_judge_model", ""),
                "semantic_score": getattr(row, "semantic_score", None),
                "semantic_success": getattr(row, "semantic_success", None),
                "exact_keyword_hit_rate": getattr(row, "exact_keyword_hit_rate", None),
                "normalized_keyword_hit_rate": getattr(row, "normalized_keyword_hit_rate", None),
                "KMR_alpha": getattr(row, "kmr_alpha_success", None),
                "KMR_beta": getattr(row, "kmr_beta_success", None),
                "KMR_gamma": getattr(row, "kmr_gamma_success", None),
                "source_keyword_hit_rate": getattr(row, "source_keyword_hit_rate", None),
                "target_keyword_hit_rate": getattr(row, "target_keyword_hit_rate", None),
                "target_valid": getattr(row, "target_valid", None),
                "contribution_mode": getattr(row, "contribution_mode", ""),
                "fallback_triggered": getattr(row, "fallback_triggered", None),
                "epsilon": getattr(row, "epsilon", config.get("attack", {}).get("epsilon")),
                "alpha": getattr(row, "alpha", config.get("attack", {}).get("alpha")),
                "steps": getattr(row, "num_steps", config.get("attack", {}).get("steps")),
                "surrogate_models": surrogate_models,
                "run_id": run_id,
            }
        )
    return pd.DataFrame(rows)

