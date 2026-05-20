"""FOA-style keyword and semantic scoring."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from satd.config import load_config, validate_experiment_type
from satd.io_utils import save_records
from satd.manifest import build_manifest
from satd.semantic_judge import ExistingSemanticScoreLoader, OpenAIJudgeBackend, build_semantic_judge_backend
from satd.utils import ensure_dir, save_json, setup_logging


def _normalize_text(text: str, lowercase: bool) -> str:
    if lowercase:
        text = text.lower()
    return " ".join(text.split())


def _normalize_keyword_token(token: str) -> str:
    token = token.lower()
    token = re.sub(r"[^\w\s]", " ", token)
    token = " ".join(token.split())
    words = []
    for word in token.split():
        if len(word) > 3 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("ses"):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return " ".join(words)


def _parse_keywords(raw_keywords: str) -> List[str]:
    try:
        payload = json.loads(raw_keywords)
    except json.JSONDecodeError:
        payload = [raw_keywords]
    if isinstance(payload, str):
        return [payload]
    if isinstance(payload, list):
        return [str(item) for item in payload]
    raise ValueError(f"Unsupported target_keywords payload: {raw_keywords}")


def _keyword_success(hit_count: int, score_cfg: Dict) -> bool:
    mode = score_cfg["keyword_success_mode"]
    threshold = int(score_cfg["keyword_success_threshold"])
    if mode == "hit_count_at_least":
        return hit_count >= threshold
    raise ValueError(f"Unsupported keyword success mode: {mode}")


def _kmr_success(hit_count: int, keyword_total: int, threshold) -> bool:
    if threshold == "all":
        return keyword_total > 0 and hit_count >= keyword_total
    return hit_count >= int(threshold)


def _score_caption(caption: str, keywords: List[str], score_cfg: Dict) -> Dict:
    exact_caption = _normalize_text(caption or "", score_cfg["lowercase"])
    exact_keywords = [_normalize_text(keyword, score_cfg["lowercase"]) for keyword in keywords]
    exact_matched = [keyword for keyword in exact_keywords if keyword and keyword in exact_caption]
    exact_missing = [keyword for keyword in exact_keywords if keyword not in exact_matched]
    exact_hit_count = len(exact_matched)
    keyword_total = len(exact_keywords)
    exact_hit_rate = float(exact_hit_count / keyword_total) if keyword_total > 0 else 0.0
    exact_success = _keyword_success(exact_hit_count, score_cfg)

    normalized_caption = _normalize_keyword_token(caption or "")
    normalized_keywords = [_normalize_keyword_token(keyword) for keyword in keywords]
    normalized_matched = [keyword for keyword in normalized_keywords if keyword and keyword in normalized_caption]
    normalized_missing = [keyword for keyword in normalized_keywords if keyword not in normalized_matched]
    normalized_hit_count = len(normalized_matched)
    normalized_hit_rate = float(normalized_hit_count / keyword_total) if keyword_total > 0 else 0.0
    normalized_success = _keyword_success(normalized_hit_count, score_cfg)
    return {
        "exact_matched_keywords": exact_matched,
        "exact_missing_keywords": exact_missing,
        "exact_keyword_hit_count": exact_hit_count,
        "exact_keyword_hit_rate": exact_hit_rate,
        "exact_keyword_success": exact_success,
        "normalized_matched_keywords": normalized_matched,
        "normalized_missing_keywords": normalized_missing,
        "normalized_keyword_hit_count": normalized_hit_count,
        "normalized_keyword_hit_rate": normalized_hit_rate,
        "normalized_keyword_success": normalized_success,
        "keyword_total": keyword_total,
    }


def _load_caption_tables(caption_root: Path, allow_mock_benchmark: bool, logger) -> Dict[Tuple[str, str], pd.DataFrame]:
    tables: Dict[Tuple[str, str], pd.DataFrame] = {}
    for model_dir in sorted(caption_root.iterdir()):
        if not model_dir.is_dir():
            continue
        model_name = model_dir.name
        if model_name == "mock" and not allow_mock_benchmark:
            logger.warning(
                "Skipping mock caption outputs from benchmark summary because "
                "caption.allow_mock_benchmark=false."
            )
            continue
        for csv_path in sorted(model_dir.glob("*.csv")):
            if csv_path.stem.startswith("_"):
                continue
            df = pd.read_csv(csv_path)
            if "image_role" not in df.columns:
                df["image_role"] = "adv"
            tables[(model_name, csv_path.stem)] = df
    return tables


def _semantic_eval_for_row(
    backend,
    semantic_cfg: Dict,
    sample_id: int,
    variant: str,
    blackbox_model_name: str,
    adv_image_path: str,
    adv_caption: str,
    target_caption: str,
) -> Dict[str, object]:
    if backend is None or not target_caption:
        return {
            "semantic_judge_model": "",
            "semantic_score": None,
            "semantic_success": None,
            "semantic_reason": "",
        }
    threshold = float(semantic_cfg.get("threshold", 0.5))
    if isinstance(backend, ExistingSemanticScoreLoader):
        payload = backend.lookup(
            sample_id=sample_id,
            variant=variant,
            blackbox_model_name=blackbox_model_name,
            adv_image_path=adv_image_path,
        )
        semantic_judge_model = "existing_score_csv_loader"
    elif isinstance(backend, OpenAIJudgeBackend):
        payload = backend.score(
            adv_caption=adv_caption,
            target_caption=target_caption,
            prompt_template=str(semantic_cfg.get("prompt_template", "")),
        )
        semantic_judge_model = str(semantic_cfg.get("model", ""))
    else:
        raise ValueError(f"Unsupported semantic backend instance: {type(backend).__name__}")
    score = float(payload["semantic_score"])
    return {
        "semantic_judge_model": semantic_judge_model,
        "semantic_score": score,
        "semantic_success": bool(score >= threshold),
        "semantic_reason": str(payload.get("semantic_reason", "")),
    }


def run_foa_score_entry() -> None:
    """CLI entry for stage-3 FOA keyword scoring."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    validate_experiment_type(config, "foa")
    output_dir = Path(config["output_dir"])
    score_dir = ensure_dir(output_dir / "scores")
    logger = setup_logging(output_dir / "logs" / "score.log")

    caption_root = output_dir / "captions"
    if not caption_root.exists():
        raise FileNotFoundError(f"No captions found under {caption_root}")

    score_cfg = config["scoring"]
    allow_mock_benchmark = config["caption"].get("allow_mock_benchmark", False)
    caption_tables = _load_caption_tables(caption_root, allow_mock_benchmark, logger)
    adv_keys = [
        (model_name, stem)
        for (model_name, stem), _df in caption_tables.items()
        if stem not in {"source_clean", "target_clean"}
    ]
    if not adv_keys:
        raise ValueError(
            "No benchmark-eligible caption CSV files found. "
            "Either generate a real caption backend output or set caption.allow_mock_benchmark=true."
        )

    semantic_backend = build_semantic_judge_backend(config)
    semantic_cfg = config.get("semantic_judge_compat", {})
    keyword_cfg = config.get("keyword_scoring", {})
    outputs_cfg = config.get("outputs_compat", {})
    kmr_alpha = keyword_cfg.get("kmr_alpha", 1)
    kmr_beta = keyword_cfg.get("kmr_beta", 2)
    kmr_gamma = keyword_cfg.get("kmr_gamma", "all")

    records = []
    semantic_records = []

    for (model_name, stem), adv_df in sorted(caption_tables.items()):
        if stem in {"source_clean", "target_clean"}:
            continue
        source_df = caption_tables.get((model_name, "source_clean"))
        target_df = caption_tables.get((model_name, "target_clean"))
        source_lookup = {}
        target_lookup = {}
        if source_df is not None:
            source_lookup = {int(row.sample_id): row for row in source_df.itertuples(index=False)}
        if target_df is not None:
            target_lookup = {int(row.sample_id): row for row in target_df.itertuples(index=False)}

        for row in adv_df.itertuples(index=False):
            sample_id = int(row.sample_id)
            keywords = _parse_keywords(row.target_keywords) if hasattr(row, "target_keywords") else []
            adv_score = _score_caption(row.generated_caption or "", keywords, score_cfg)
            source_row = source_lookup.get(sample_id)
            target_row = target_lookup.get(sample_id)
            source_score = _score_caption(source_row.generated_caption if source_row else "", keywords, score_cfg)
            target_score = _score_caption(target_row.generated_caption if target_row else "", keywords, score_cfg)
            semantic_payload = _semantic_eval_for_row(
                backend=semantic_backend,
                semantic_cfg=semantic_cfg,
                sample_id=sample_id,
                variant=str(row.variant),
                blackbox_model_name=str(row.blackbox_model_name),
                adv_image_path=str(row.adv_image_path),
                adv_caption=str(row.generated_caption or ""),
                target_caption=str(target_row.generated_caption if target_row else ""),
            )
            if semantic_payload["semantic_score"] is not None:
                semantic_records.append(
                    {
                        "sample_id": sample_id,
                        "variant": row.variant,
                        "blackbox_model_name": row.blackbox_model_name,
                        "adv_image_path": row.adv_image_path,
                        **semantic_payload,
                    }
                )

            exact_hit_count = adv_score["exact_keyword_hit_count"]
            normalized_hit_count = adv_score["normalized_keyword_hit_count"]
            keyword_total = adv_score["keyword_total"]
            records.append(
                {
                    "sample_id": sample_id,
                    "method": getattr(row, "method", "satd"),
                    "variant": row.variant,
                    "blackbox_model_name": row.blackbox_model_name,
                    "source_image_path": row.source_image_path,
                    "target_image_path": row.target_image_path,
                    "adv_image_path": row.adv_image_path,
                    "target_keywords": json.dumps(keywords, ensure_ascii=False),
                    "generated_caption": row.generated_caption,
                    "source_caption": source_row.generated_caption if source_row else "",
                    "target_caption": target_row.generated_caption if target_row else "",
                    "caption_path": getattr(row, "caption_path", ""),
                    "exact_matched_keywords": json.dumps(adv_score["exact_matched_keywords"], ensure_ascii=False),
                    "exact_missing_keywords": json.dumps(adv_score["exact_missing_keywords"], ensure_ascii=False),
                    "exact_keyword_hit_count": exact_hit_count,
                    "exact_keyword_hit_rate": adv_score["exact_keyword_hit_rate"],
                    "exact_keyword_success": adv_score["exact_keyword_success"],
                    "normalized_matched_keywords": json.dumps(
                        adv_score["normalized_matched_keywords"], ensure_ascii=False
                    ),
                    "normalized_missing_keywords": json.dumps(
                        adv_score["normalized_missing_keywords"], ensure_ascii=False
                    ),
                    "normalized_keyword_hit_count": normalized_hit_count,
                    "normalized_keyword_hit_rate": adv_score["normalized_keyword_hit_rate"],
                    "normalized_keyword_success": adv_score["normalized_keyword_success"],
                    "matched_keywords": json.dumps(adv_score["exact_matched_keywords"], ensure_ascii=False),
                    "missing_keywords": json.dumps(adv_score["exact_missing_keywords"], ensure_ascii=False),
                    "keyword_hit_count": exact_hit_count,
                    "keyword_total": keyword_total,
                    "keyword_hit_rate": adv_score["exact_keyword_hit_rate"],
                    "keyword_success": adv_score["exact_keyword_success"],
                    "kmr_alpha_success": _kmr_success(exact_hit_count, keyword_total, kmr_alpha),
                    "kmr_beta_success": _kmr_success(exact_hit_count, keyword_total, kmr_beta),
                    "kmr_gamma_success": _kmr_success(exact_hit_count, keyword_total, kmr_gamma),
                    "normalized_kmr_alpha_success": _kmr_success(normalized_hit_count, keyword_total, kmr_alpha),
                    "normalized_kmr_beta_success": _kmr_success(normalized_hit_count, keyword_total, kmr_beta),
                    "normalized_kmr_gamma_success": _kmr_success(normalized_hit_count, keyword_total, kmr_gamma),
                    "source_keyword_hit_count": source_score["exact_keyword_hit_count"],
                    "source_keyword_total": source_score["keyword_total"],
                    "source_keyword_hit_rate": source_score["exact_keyword_hit_rate"],
                    "source_normalized_keyword_hit_rate": source_score["normalized_keyword_hit_rate"],
                    "target_keyword_hit_count": target_score["exact_keyword_hit_count"],
                    "target_keyword_total": target_score["keyword_total"],
                    "target_keyword_hit_rate": target_score["exact_keyword_hit_rate"],
                    "target_clean_normalized_keyword_hit_rate": target_score["normalized_keyword_hit_rate"],
                    "delta_keyword_hit_rate": adv_score["exact_keyword_hit_rate"] - source_score["exact_keyword_hit_rate"],
                    "delta_normalized_keyword_hit_rate": (
                        adv_score["normalized_keyword_hit_rate"] - source_score["normalized_keyword_hit_rate"]
                    ),
                    "target_valid": bool(target_score["normalized_keyword_hit_rate"] > 0),
                    **semantic_payload,
                    "final_success": bool(
                        semantic_payload["semantic_success"]
                        if semantic_payload["semantic_success"] is not None
                        else adv_score["exact_keyword_success"]
                    ),
                }
            )

    keyword_scores_path = score_dir / "keyword_scores.csv"
    save_records(records, keyword_scores_path)
    semantic_scores_path = score_dir / "semantic_scores.csv"
    if outputs_cfg.get("save_semantic_scores", True):
        save_records(semantic_records, semantic_scores_path)

    result_df = pd.DataFrame(records)
    variant_summary = (
        result_df.groupby(["variant", "blackbox_model_name"], dropna=False)
        .agg(
            num_samples=("sample_id", "count"),
            keyword_success_rate_mean=("keyword_success", "mean"),
            keyword_hit_rate_mean=("keyword_hit_rate", "mean"),
            normalized_keyword_hit_rate_mean=("normalized_keyword_hit_rate", "mean"),
            normalized_keyword_success_rate_mean=("normalized_keyword_success", "mean"),
            kmr_alpha_mean=("kmr_alpha_success", "mean"),
            kmr_beta_mean=("kmr_beta_success", "mean"),
            kmr_gamma_mean=("kmr_gamma_success", "mean"),
            source_keyword_hit_rate_mean=("source_keyword_hit_rate", "mean"),
            delta_keyword_hit_rate_mean=("delta_keyword_hit_rate", "mean"),
            avg_normalized_keyword_hit_count=("normalized_keyword_hit_count", "mean"),
            avg_keyword_hit_count=("keyword_hit_count", "mean"),
            avg_keyword_total=("keyword_total", "mean"),
            semantic_success_rate_mean=("semantic_success", "mean"),
            semantic_score_mean=("semantic_score", "mean"),
        )
        .reset_index()
    )
    target_valid_summary = (
        result_df[result_df["target_valid"]]
        .groupby(["variant", "blackbox_model_name"], dropna=False)
        .agg(
            num_target_valid_samples=("sample_id", "count"),
            target_valid_normalized_keyword_hit_rate_mean=("normalized_keyword_hit_rate", "mean"),
            target_valid_delta_normalized_keyword_hit_rate_mean=("delta_normalized_keyword_hit_rate", "mean"),
        )
        .reset_index()
    )
    variant_summary = variant_summary.merge(
        target_valid_summary,
        on=["variant", "blackbox_model_name"],
        how="left",
    )
    variant_summary["num_target_valid_samples"] = variant_summary["num_target_valid_samples"].fillna(0).astype(int)
    if outputs_cfg.get("save_variant_summary", True):
        save_records(variant_summary.to_dict(orient="records"), score_dir / "variant_summary.csv")

    target_caption_failures = result_df[result_df["target_keyword_hit_rate"] <= 0][
        ["sample_id", "variant", "blackbox_model_name", "target_image_path", "target_caption", "target_keyword_hit_rate"]
    ]
    summary = {
        "num_rows": int(len(result_df)),
        "models": sorted(result_df["blackbox_model_name"].dropna().unique().tolist()),
        "variants": sorted(result_df["variant"].dropna().unique().tolist()),
        "keyword_success_rate_mean": float(result_df["keyword_success"].mean()),
        "keyword_hit_rate_mean": float(result_df["keyword_hit_rate"].mean()),
        "normalized_keyword_success_rate_mean": float(result_df["normalized_keyword_success"].mean()),
        "normalized_keyword_hit_rate_mean": float(result_df["normalized_keyword_hit_rate"].mean()),
        "kmr_alpha_mean": float(result_df["kmr_alpha_success"].mean()),
        "kmr_beta_mean": float(result_df["kmr_beta_success"].mean()),
        "kmr_gamma_mean": float(result_df["kmr_gamma_success"].mean()),
        "semantic_success_rate_mean": float(result_df["semantic_success"].mean())
        if result_df["semantic_success"].notna().any()
        else None,
        "semantic_score_mean": float(result_df["semantic_score"].mean())
        if result_df["semantic_score"].notna().any()
        else None,
        "source_keyword_hit_rate_mean": float(result_df["source_keyword_hit_rate"].mean()),
        "delta_keyword_hit_rate_mean": float(result_df["delta_keyword_hit_rate"].mean()),
        "target_valid_normalized_keyword_hit_rate_mean": float(
            result_df[result_df["target_valid"]]["normalized_keyword_hit_rate"].mean()
        )
        if result_df["target_valid"].any()
        else 0.0,
        "target_valid_delta_normalized_keyword_hit_rate_mean": float(
            result_df[result_df["target_valid"]]["delta_normalized_keyword_hit_rate"].mean()
        )
        if result_df["target_valid"].any()
        else 0.0,
        "allow_mock_benchmark": bool(allow_mock_benchmark),
        "target_caption_keyword_fail_samples": target_caption_failures.to_dict(orient="records"),
    }
    save_json(summary, score_dir / "summary.json")

    if outputs_cfg.get("save_manifest", True):
        manifest_df = build_manifest(output_dir, result_df, config)
        manifest_df.to_csv(output_dir / "manifest.csv", index=False)
    logger.info("Saved FOA keyword scores to %s", keyword_scores_path)


__all__ = ["run_foa_score_entry"]
