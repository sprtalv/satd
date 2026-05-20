"""FOA-style pair construction and flexible keywords parsing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from satd.data import stringify_keywords


def _sort_image_paths(image_dir: Path, extensions: List[str]) -> List[Path]:
    files = []
    for extension in extensions:
        files.extend(image_dir.glob(f"*{extension}"))
    def sort_key(path: Path):
        stem = path.stem
        if stem.isdigit():
            return (0, int(stem))
        return (1, stem)
    return sorted({path.resolve() for path in files}, key=sort_key)


def parse_keywords_json(path: str | Path) -> Dict[str, List[str]]:
    """Parse flexible keyword JSON structures into a normalized mapping."""
    keywords_path = Path(path)
    if not keywords_path.exists():
        raise FileNotFoundError(f"keywords.json not found: {keywords_path}")

    with keywords_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    parsed: Dict[str, List[str]] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            parsed[str(key)] = stringify_keywords(value)
        return parsed

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError(
                    "Unsupported keywords.json list entry. Expected dict entries with "
                    "'index' and 'keywords' fields."
                )
            if "keywords" not in item:
                raise ValueError(
                    "Unsupported keywords.json entry. Expected at least a 'keywords' field."
                )
            if "index" in item:
                parsed[str(item["index"])] = stringify_keywords(item["keywords"])
                continue
            if "image" in item:
                image_name = str(item["image"])
                parsed[Path(image_name).stem] = stringify_keywords(item["keywords"])
                continue
            raise ValueError(
                "Unsupported keywords.json list entry. Expected either "
                "{'index': ..., 'keywords': ...} or {'image': ..., 'keywords': ...}."
            )
        return parsed

    raise ValueError(
        "Unsupported keywords.json structure. Supported examples: "
        '{"0": ["keyword1", "keyword2"]} or '
        '[{"index": 0, "keywords": ["keyword1", "keyword2"]}] . '
        "Please provide a sample keywords.json if your format differs."
    )


def build_pairs_from_config(config: Dict) -> pd.DataFrame:
    """Build FOA-style source-target pairs from config."""
    pairs_csv = config.get("pairs_csv", "")
    if pairs_csv:
        df = pd.read_csv(pairs_csv)
        required = {
            "sample_id",
            "source_image_path",
            "target_image_path",
            "target_keywords",
            "source_index",
            "target_index",
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"pairs.csv missing required columns: {sorted(missing)}")
        return df

    pairing_cfg = config["pairing"]
    source_dir = Path(config["source_image_dir"])
    target_dir = Path(config["target_image_dir"])
    keywords_map = parse_keywords_json(config["keywords_json"])
    source_images = _sort_image_paths(source_dir, pairing_cfg["source_extensions"])
    target_images = _sort_image_paths(target_dir, pairing_cfg["target_extensions"])

    if not source_images:
        raise ValueError(f"No source images found in {source_dir}")
    if not target_images:
        raise ValueError(f"No target images found in {target_dir}")

    limit = min(config.get("limit_samples", len(source_images)), len(source_images), len(target_images))
    records = []
    for index in range(limit):
        target_key = str(index)
        target_path = target_images[index]
        keywords = keywords_map.get(target_path.stem, keywords_map.get(target_key, []))
        records.append(
            {
                "sample_id": index,
                "source_image_path": str(source_images[index]),
                "target_image_path": str(target_path),
                "target_keywords": json.dumps(keywords, ensure_ascii=False),
                "source_index": index,
                "target_index": index,
            }
        )
    return pd.DataFrame(records)
