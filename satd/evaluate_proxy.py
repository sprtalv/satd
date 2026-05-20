"""Classification proxy sanity-check runner."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from satd.config import load_config, validate_experiment_type
from satd.data import load_proxy_labels
from satd.io_utils import save_records
from satd.utils import ensure_dir, save_json, save_yaml, setup_logging


def run_proxy_entry() -> None:
    """CLI entry for proxy evaluation.

    This first version only validates input structure and emits a clear placeholder summary.
    The main FOA line is the primary implementation target.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    validate_experiment_type(config, "proxy")
    output_dir = ensure_dir(config["output_dir"])
    ensure_dir(output_dir / "logs")
    logger = setup_logging(output_dir / "logs" / "proxy.log")
    save_yaml(config, output_dir / "config_used.yaml")

    df = load_proxy_labels(config["label_csv"], limit_samples=config.get("limit_samples"))
    logger.info("Loaded %d proxy rows", len(df))

    results = []
    for row in df.itertuples(index=False):
        results.append(
            {
                "image_path": row.image_path,
                "source_label": row.source_label,
                "target_label": row.target_label,
                "tasr_all": None,
                "tasr_clean_correct": None,
                "target_logit_gain": None,
                "target_margin_gain": None,
                "status": "proxy_placeholder",
            }
        )

    save_records(results, output_dir / "results.csv")
    save_json(
        {
            "num_rows": len(results),
            "status": "proxy_placeholder",
            "note": "FOA main line is implemented first. Classification proxy is scaffolded for extension.",
        },
        output_dir / "summary.json",
    )


__all__ = ["run_proxy_entry"]
