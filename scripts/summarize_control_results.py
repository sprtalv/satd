"""Summarize Stage C matched-control outputs."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_mapping(value) -> dict:
    if isinstance(value, dict):
        return value
    if pd.isna(value):
        return {}
    text = str(value)
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def _ensemble_mean_from_mapping(series: pd.Series) -> float:
    values = []
    for item in series:
        mapping = _parse_mapping(item)
        if mapping:
            values.append(float(np.mean([float(v) for v in mapping.values()])))
    return float(np.mean(values)) if values else float("nan")


def build_summary(control_df: pd.DataFrame, attack_df: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    target_sim_by_variant = {}
    source_sim_by_variant = {}
    if attack_df is not None and not attack_df.empty:
        for variant, subset in attack_df.groupby("variant", sort=False):
            target_sim_by_variant[variant] = _ensemble_mean_from_mapping(subset["per_surrogate_target_similarity_adv"])
            if "per_surrogate_source_similarity_adv" in subset.columns:
                source_sim_by_variant[variant] = _ensemble_mean_from_mapping(subset["per_surrogate_source_similarity_adv"])
    for variant, subset in control_df.groupby("variant", sort=False):
        rows.append(
            {
                "variant": variant,
                "num_samples": int(subset["sample_id"].nunique()) if "sample_id" in subset.columns else int(len(subset) // 2),
                "candidate_pool_size_mean": float(subset["candidate_pool_size"].mean()) if "candidate_pool_size" in subset.columns else float("nan"),
                "stable_count_mean": float(subset["stable_count"].mean()),
                "fragile_count_mean": float(subset["fragile_count"].mean()),
                "total_contribution_rel_error_mean": float(subset["total_contribution_rel_error"].mean()),
                "total_contribution_rel_error_median": float(subset["total_contribution_rel_error"].median()),
                "stable_contribution_rel_error_mean": float(subset["stable_contribution_rel_error"].mean()),
                "fragile_contribution_rel_error_mean": float(subset["fragile_contribution_rel_error"].mean()),
                "stable_hist_l1_mean": float(subset["stable_hist_l1"].mean()) if "stable_hist_l1" in subset.columns else float("nan"),
                "fragile_hist_l1_mean": float(subset["fragile_hist_l1"].mean()) if "fragile_hist_l1" in subset.columns else float("nan"),
                "contribution_hist_l1_mean": float(subset["contribution_hist_l1"].mean()),
                "matching_failure_rate": float(subset["matching_failure"].astype(float).mean()),
                "stable_fragile_overlap_ratio_mean": float(subset["stable_fragile_overlap_ratio"].mean()) if "stable_fragile_overlap_ratio" in subset.columns else float("nan"),
                "jaccard_ctrl_stable_vs_satd_stable_mean": float(subset["jaccard_ctrl_stable_vs_satd_stable"].mean()) if "jaccard_ctrl_stable_vs_satd_stable" in subset.columns else float("nan"),
                "jaccard_ctrl_fragile_vs_satd_fragile_mean": float(subset["jaccard_ctrl_fragile_vs_satd_fragile"].mean()) if "jaccard_ctrl_fragile_vs_satd_fragile" in subset.columns else float("nan"),
                "jaccard_ctrl_all_vs_satd_all_mean": float(subset["jaccard_ctrl_all_vs_satd_all"].mean()) if "jaccard_ctrl_all_vs_satd_all" in subset.columns else float("nan"),
                "same_all_mask_as_satd_rate": float(subset["same_all_mask_as_satd"].astype(float).mean()) if "same_all_mask_as_satd" in subset.columns else float("nan"),
                "matching_failure_reason_freq": subset["matching_failure_reason"].fillna("").value_counts().to_dict() if "matching_failure_reason" in subset.columns else {},
                "final_target_sim_mean": target_sim_by_variant.get(variant, float("nan")),
                "final_source_sim_mean": source_sim_by_variant.get(variant, float("nan")),
            }
        )
    return pd.DataFrame(rows).sort_values("variant").reset_index(drop=True)


def pass_label(value: float) -> str:
    if value <= 0.05:
        return "STRONG PASS"
    if value <= 0.10:
        return "PASS"
    return "FAIL"


def build_markdown(summary: pd.DataFrame) -> str:
    lines = [
        "# Control Summary",
        "",
        "## Judgement",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"- {row.variant}: {pass_label(float(row.total_contribution_rel_error_mean))} "
            f"(mean={float(row.total_contribution_rel_error_mean):.6f}, median={float(row.total_contribution_rel_error_median):.6f}, "
            f"hist_l1={float(row.contribution_hist_l1_mean):.6f}, overlap={float(row.stable_fragile_overlap_ratio_mean):.6f}, "
            f"failure_rate={float(row.matching_failure_rate):.3f}, "
            f"jaccard_all={float(row.jaccard_ctrl_all_vs_satd_all_mean):.6f}, same_all_rate={float(row.same_all_mask_as_satd_rate):.3f}, "
            f"reasons={row.matching_failure_reason_freq})"
        )
        if row.variant in {"contribution_sum_matched", "contribution_distribution_matched"}:
            if float(row.jaccard_ctrl_all_vs_satd_all_mean) >= 0.95 or float(row.same_all_mask_as_satd_rate) >= 0.95:
                lines.append("- Matched control may be too close to SATD masks; interpret mechanism comparison carefully.")
            elif float(row.total_contribution_rel_error_mean) <= 0.05 and float(row.jaccard_ctrl_all_vs_satd_all_mean) < 0.95:
                lines.append("- Contribution matching is strong and controls remain distinguishable from SATD masks.")
    lines.extend(
        [
            "",
            "只有 contribution-matched control 质量通过后，才能把 SATD 的增益解释为 stability-aware organization，而不是 high-contribution selection。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    control_path = output_dir / "control_diagnostics.csv"
    attack_path = output_dir / "attack_metadata.csv"
    control_df = pd.read_csv(control_path)
    attack_df = pd.read_csv(attack_path) if attack_path.exists() else None
    summary = build_summary(control_df, attack_df)
    summary.to_csv(output_dir / "control_summary.csv", index=False)
    (output_dir / "control_summary.md").write_text(build_markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
