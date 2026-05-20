"""Image loading utilities for FOA pairs and proxy samples."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
from PIL import Image


def load_rgb_image(path: str | Path) -> Image.Image:
    """Load an image in RGB mode."""
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    return Image.open(image_path).convert("RGB")


def load_proxy_labels(label_csv: str | Path, limit_samples: int | None = None) -> pd.DataFrame:
    """Load proxy labels from CSV."""
    df = pd.read_csv(label_csv)
    required = {"image_path", "source_label", "target_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Proxy label CSV missing required columns: {sorted(missing)}")
    if limit_samples is not None:
        df = df.head(limit_samples).copy()
    return df


def stringify_keywords(raw_keywords) -> List[str]:
    """Normalize keyword payloads to a list of strings."""
    if raw_keywords is None:
        return []
    if isinstance(raw_keywords, str):
        return [raw_keywords]
    if isinstance(raw_keywords, list):
        return [str(item) for item in raw_keywords]
    raise ValueError(f"Unsupported keyword payload type: {type(raw_keywords).__name__}")
