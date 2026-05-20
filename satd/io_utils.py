"""Helpers for structured CSV and JSON IO."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


def save_records(records: Iterable[Mapping], path: str | Path) -> None:
    """Save iterable records to CSV."""
    df = pd.DataFrame(list(records))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV into a DataFrame."""
    return pd.read_csv(path)
