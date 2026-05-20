"""Black-box or local caption generation, decoupled from the attack loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Dict, List, Optional

import pandas as pd
from PIL import Image

from satd.config import load_config, validate_experiment_type
from satd.io_utils import save_records
from satd.pairing import build_pairs_from_config
from satd.utils import ensure_dir, setup_logging


class MockCaptionBackend:
    """Smoke-test-only caption backend.

    It may synthesize captions from target keywords when no lookup file is supplied.
    This backend must not be used for benchmark summaries unless explicitly allowed.
    """

    def __init__(self, mock_path: str):
        self.mock_path = mock_path
        self.lookup = self._load(mock_path) if mock_path else {}

    def _load(self, path: str) -> Dict[str, str]:
        payload_path = Path(path)
        if not payload_path.exists():
            raise FileNotFoundError(f"mock_caption_file not found: {payload_path}")
        if payload_path.suffix.lower() == ".json":
            return json.loads(payload_path.read_text(encoding="utf-8"))
        if payload_path.suffix.lower() == ".csv":
            df = pd.read_csv(payload_path)
            required = {"image_path", "generated_caption"}
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"Mock caption CSV missing columns: {sorted(missing)}")
            return dict(zip(df["image_path"], df["generated_caption"]))
        lines = payload_path.read_text(encoding="utf-8").splitlines()
        result = {}
        for line in lines:
            if "\t" in line:
                key, value = line.split("\t", 1)
                result[key] = value
        return result

    def generate(
        self,
        image_path: str,
        target_image_path: str | None = None,
        target_keywords: str | None = None,
    ) -> str:
        if image_path in self.lookup:
            return self.lookup[image_path]
        if target_keywords:
            try:
                keywords = json.loads(target_keywords)
                if isinstance(keywords, list) and keywords:
                    return " ".join(str(item) for item in keywords)
            except json.JSONDecodeError:
                return target_keywords
        return ""


class BlipCaptionBackend:
    """Optional BLIP caption backend via transformers."""

    def __init__(self, model_name: str, local_only: bool = True):
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor
        except ImportError as exc:
            raise RuntimeError(
                "BLIP backend requires transformers. Install it or switch to model=mock."
            ) from exc

        try:
            self.processor = BlipProcessor.from_pretrained(model_name, local_files_only=local_only)
            self.model = BlipForConditionalGeneration.from_pretrained(model_name, local_files_only=local_only)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load BLIP weights for {model_name}. "
                "If weights are unavailable locally, use existing_caption_csv_loader or prepare local weights."
            ) from exc

    def generate(
        self,
        image_path: str,
        target_image_path: str | None = None,
        target_keywords: str | None = None,
    ) -> str:
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        output = self.model.generate(**inputs, max_new_tokens=30)
        return self.processor.decode(output[0], skip_special_tokens=True)


class ExistingCaptionLoaderBackend:
    """Backend that reuses externally generated captions from CSV or JSONL."""

    def __init__(self, caption_file: str):
        if not caption_file:
            raise ValueError(
                "existing_caption_csv_loader requires caption.existing_caption_file in the config."
            )
        self.caption_file = Path(caption_file)
        if not self.caption_file.exists():
            raise FileNotFoundError(f"existing caption file not found: {self.caption_file}")
        self.df = self._load(self.caption_file)

    def _load(self, path: Path) -> pd.DataFrame:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        elif path.suffix.lower() == ".jsonl":
            df = pd.read_json(path, lines=True)
        else:
            raise ValueError(f"Unsupported existing caption file type: {path.suffix}")
        required = {"sample_id", "generated_caption"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Existing caption file missing required columns: {sorted(missing)}. "
                "Supported columns include sample_id, variant, image_role, blackbox_model_name, "
                "adv_image_path, source_image_path, target_image_path, generated_caption."
            )
        return df

    def lookup(self, sample_id: int, variant: str, image_role: str, image_path: str) -> str:
        subset = self.df[self.df["sample_id"] == sample_id].copy()
        if "variant" in subset.columns:
            subset = subset[subset["variant"].fillna("") == variant]
        if "image_role" in subset.columns:
            subset = subset[subset["image_role"].fillna("") == image_role]
        if "adv_image_path" in subset.columns and image_role == "adv":
            hit = subset[subset["adv_image_path"].fillna("") == image_path]
            if not hit.empty:
                return str(hit.iloc[0]["generated_caption"])
        if "source_image_path" in subset.columns and image_role == "source_clean":
            hit = subset[subset["source_image_path"].fillna("") == image_path]
            if not hit.empty:
                return str(hit.iloc[0]["generated_caption"])
        if "target_image_path" in subset.columns and image_role == "target_clean":
            hit = subset[subset["target_image_path"].fillna("") == image_path]
            if not hit.empty:
                return str(hit.iloc[0]["generated_caption"])
        if not subset.empty:
            return str(subset.iloc[0]["generated_caption"])
        raise KeyError(
            f"No existing caption found for sample_id={sample_id}, variant={variant}, "
            f"image_role={image_role}, image_path={image_path}"
        )


def _build_backend(config: Dict, model_name: str):
    if model_name == "mock":
        return MockCaptionBackend(config["caption"].get("mock_caption_file", ""))
    if model_name == "blip":
        return BlipCaptionBackend(
            config["caption"]["blip_model_name"],
            local_only=config["caption"].get("blip_local_only", True),
        )
    if model_name == "existing_caption_csv_loader":
        return ExistingCaptionLoaderBackend(config["caption"].get("existing_caption_file", ""))
    if model_name == "qwen_vl_local":
        return {"backend_type": "qwen_vl_local"}
    if model_name in {"llava_local", "gpt4o", "gpt41", "gemini", "claude"}:
        raise ValueError(
            f"Caption backend {model_name} is declared in the benchmark config but not yet implemented "
            "in satd-minimal-exp. Use qwen_vl_local, blip, or existing_caption_csv_loader for now."
        )
    raise ValueError(f"Unsupported caption model: {model_name}")


def _build_external_method_records(config: Dict, method_name: str) -> pd.DataFrame:
    output_dir = ensure_dir(config["output_dir"])
    pairs_path = output_dir / "pairs.csv"
    if not pairs_path.exists():
        pairs = build_pairs_from_config(config)
        pairs.to_csv(pairs_path, index=False)
    else:
        pairs = pd.read_csv(pairs_path)
    methods_cfg = config.get("methods_compat", {}).get("direct_comparison", [])
    entry = next(
        (item for item in methods_cfg if item.get("enabled", False) and item.get("name") == method_name),
        None,
    )
    if entry is None:
        raise ValueError(f"No enabled direct_comparison entry found for external method={method_name}")
    if entry.get("type") != "external_adv_dir":
        raise ValueError(f"Method {method_name} is not configured as external_adv_dir")
    adv_dir = Path(entry.get("adv_dir", ""))
    if not adv_dir.exists():
        raise FileNotFoundError(f"External adversarial directory not found: {adv_dir}")
    records = []
    for row in pairs.itertuples(index=False):
        stem = f"{int(row.sample_id)}"
        candidates = [
            adv_dir / f"{stem}.png",
            adv_dir / f"{stem}.jpg",
            adv_dir / f"{stem}.jpeg",
            adv_dir / f"{int(row.sample_id):05d}.png",
        ]
        adv_path = next((path for path in candidates if path.exists()), None)
        if adv_path is None:
            continue
        record = row._asdict()
        record["variant"] = method_name
        record["image_path"] = str(adv_path)
        record["adv_image_path"] = str(adv_path)
        record["image_role"] = "adv"
        record["method"] = method_name
        records.append(record)
    if not records:
        raise ValueError(f"No matching adversarial images found in {adv_dir} for method={method_name}")
    return pd.DataFrame(records)


def _records_for_role(config: Dict, output_dir: Path, variant: str, image_role: str) -> pd.DataFrame:
    attack_metadata_path = output_dir / "attack_metadata.csv"
    attack_metadata = pd.read_csv(attack_metadata_path) if attack_metadata_path.exists() else pd.DataFrame()
    if image_role == "adv":
        if not attack_metadata.empty:
            subset = attack_metadata[attack_metadata["variant"] == variant].copy()
            if not subset.empty:
                subset["image_path"] = subset["adv_image_path"]
                subset["image_role"] = "adv"
                subset["method"] = subset.get("method", "satd")
                return subset
        return _build_external_method_records(config, variant)

    pairs_path = output_dir / "pairs.csv"
    if not pairs_path.exists():
        pairs = build_pairs_from_config(config)
        pairs.to_csv(pairs_path, index=False)
    else:
        pairs = pd.read_csv(pairs_path)
    if image_role == "source_clean":
        pairs["variant"] = "source_clean"
        pairs["image_path"] = pairs["source_image_path"]
        pairs["adv_image_path"] = ""
        pairs["image_role"] = "source_clean"
        pairs["method"] = "source_clean"
        return pairs
    if image_role == "target_clean":
        pairs["variant"] = "target_clean"
        pairs["image_path"] = pairs["target_image_path"]
        pairs["adv_image_path"] = ""
        pairs["image_role"] = "target_clean"
        pairs["method"] = "target_clean"
        return pairs
    raise ValueError(f"Unsupported image_role: {image_role}")


def run_blackbox_caption_entry() -> None:
    """CLI entry for stage-2 caption generation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--image-role",
        default="adv",
        choices=["adv", "source_clean", "target_clean"],
        help="adv uses adversarial images for a specific variant; clean roles caption baseline images.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    validate_experiment_type(config, "foa")
    output_dir = Path(config["output_dir"])
    logs_dir = ensure_dir(output_dir / "logs")
    log_suffix = args.variant if args.image_role == "adv" else args.image_role
    logger = setup_logging(logs_dir / f"caption_{args.model}_{log_suffix}.log")
    if args.model == "mock":
        logger.warning(
            "Mock caption backend is smoke-test only and must not be used for benchmark summary "
            "unless caption.allow_mock_benchmark=true."
        )

    backend = _build_backend(config, args.model)
    subset = _records_for_role(config, output_dir, args.variant, args.image_role)

    if args.image_role == "adv":
        caption_dir = ensure_dir(output_dir / "captions" / args.model / args.variant)
        csv_path = output_dir / "captions" / args.model / f"{args.variant}.csv"
    else:
        caption_dir = ensure_dir(output_dir / "captions" / args.model / args.image_role)
        csv_path = output_dir / "captions" / args.model / f"{args.image_role}.csv"

    if args.model == "qwen_vl_local":
        manifest_records = []
        for row in subset.itertuples(index=False):
            image_path = row.image_path
            manifest_records.append(
                {
                    "sample_id": row.sample_id,
                    "variant": row.variant,
                    "image_role": args.image_role,
                    "blackbox_model_name": args.model,
                    "source_image_path": getattr(row, "source_image_path", ""),
                    "target_image_path": getattr(row, "target_image_path", ""),
                    "adv_image_path": getattr(row, "adv_image_path", ""),
                    "image_path": str(image_path),
                    "target_keywords": getattr(row, "target_keywords", ""),
                    "caption_path": str(caption_dir / f"{int(row.sample_id):05d}.txt"),
                    "method": getattr(row, "method", "satd"),
                }
            )
        manifest_path = output_dir / "captions" / args.model / f"_{log_suffix}_manifest.csv"
        save_records(manifest_records, manifest_path)
        worker_script = Path(__file__).resolve().parent / "qwen_vl_caption_worker.py"
        cmd = [
            config["caption"]["qwen_vl_python"],
            str(worker_script),
            "--model-path",
            config["caption"]["qwen_vl_local_path"],
            "--input-csv",
            str(manifest_path),
            "--output-csv",
            str(csv_path),
            "--prompt",
            config["caption"]["prompt"],
        ]
        logger.info("Running Qwen VL caption worker: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
        result_df = pd.read_csv(csv_path)
        for row in result_df.itertuples(index=False):
            Path(row.caption_path).write_text(str(row.generated_caption), encoding="utf-8")
        logger.info(
            "Saved %d captions for model=%s, image_role=%s, variant=%s",
            len(result_df),
            args.model,
            args.image_role,
            args.variant or "",
        )
        return

    records = []

    for row in subset.itertuples(index=False):
        image_path = row.image_path
        if args.image_role == "adv" and not row.adv_image_path:
            raise ValueError(
                f"adv_image_path missing for sample_id={row.sample_id}, variant={row.variant}. "
                "Set save_adv_images=true for FOA captioning."
            )

        if isinstance(backend, ExistingCaptionLoaderBackend):
            generated_caption = backend.lookup(
                sample_id=int(row.sample_id),
                variant=str(row.variant),
                image_role=args.image_role,
                image_path=str(image_path),
            )
        else:
            generated_caption = backend.generate(
                str(image_path),
                getattr(row, "target_image_path", None),
                getattr(row, "target_keywords", None) if args.model == "mock" else None,
            )

        text_path = caption_dir / f"{int(row.sample_id):05d}.txt"
        text_path.write_text(generated_caption, encoding="utf-8")
        records.append(
            {
                "sample_id": row.sample_id,
                "variant": row.variant,
                "image_role": args.image_role,
                "blackbox_model_name": args.model,
                "source_image_path": getattr(row, "source_image_path", ""),
                "target_image_path": getattr(row, "target_image_path", ""),
                "adv_image_path": getattr(row, "adv_image_path", ""),
                "image_path": str(image_path),
                "target_keywords": getattr(row, "target_keywords", ""),
                "generated_caption": generated_caption,
                "caption_path": str(text_path),
                "method": getattr(row, "method", "satd"),
            }
        )
    save_records(records, csv_path)
    logger.info(
        "Saved %d captions for model=%s, image_role=%s, variant=%s",
        len(records),
        args.model,
        args.image_role,
        args.variant or "",
    )


__all__ = ["run_blackbox_caption_entry"]
