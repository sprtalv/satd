"""Summarize gated-hybrid experiment outputs into CSV tables and a markdown report."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


VARIANT_COLUMNS = {
    "global_only": "global_delta",
    "satd_margin_rep": "rep_delta",
    "satd_margin_grad": "grad_delta",
    "satd_margin_hybrid_linear_alpha075": "fixed_hybrid075_delta",
    "satd_margin_gated_hybrid_alphaMax03": "gated_alpha03_delta",
    "satd_margin_gated_hybrid_alphaMax05": "gated_alpha05_delta",
}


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


def _ensemble_delta(row: pd.Series) -> float:
    mapping = _parse_mapping(row["per_surrogate_delta_target_similarity"])
    if not mapping:
        return float("nan")
    return float(np.mean([float(v) for v in mapping.values()]))


def _dict_mean(series: pd.Series, key: str) -> float:
    values = []
    for item in series:
        mapping = _parse_mapping(item)
        if key in mapping:
            values.append(float(mapping[key]))
    return float(np.mean(values)) if values else float("nan")


def build_summary(metadata: pd.DataFrame) -> pd.DataFrame:
    df = metadata.copy()
    df["ensemble_delta"] = df.apply(_ensemble_delta, axis=1)
    global_delta = df[df["variant"] == "global_only"][["sample_id", "ensemble_delta"]].rename(columns={"ensemble_delta": "global_delta"})
    rep_delta = df[df["variant"] == "satd_margin_rep"][["sample_id", "ensemble_delta"]].rename(columns={"ensemble_delta": "rep_delta"})
    fixed_delta = df[df["variant"] == "satd_margin_hybrid_linear_alpha075"][["sample_id", "ensemble_delta"]].rename(columns={"ensemble_delta": "fixed_hybrid075_delta"})
    df = df.merge(global_delta, on="sample_id", how="left")
    df = df.merge(rep_delta, on="sample_id", how="left")
    df = df.merge(fixed_delta, on="sample_id", how="left")

    rows = []
    for variant, subset in df.groupby("variant", sort=False):
        ensemble_delta = subset["ensemble_delta"].astype(float)
        rep_available = subset["rep_delta"].notna()
        fixed_available = subset["fixed_hybrid075_delta"].notna()
        rows.append(
            {
                "variant": variant,
                "stability_mode": subset["stability_mode"].mode().iat[0] if not subset["stability_mode"].mode().empty else "",
                "alpha_max": float(subset["alpha_max"].mean()) if "alpha_max" in subset else 0.0,
                "num_samples": int(len(subset)),
                "ensemble_delta_target_similarity_mean": float(ensemble_delta.mean()),
                "ensemble_delta_target_similarity_std": float(ensemble_delta.std(ddof=0)),
                "ensemble_delta_target_similarity_median": float(ensemble_delta.median()),
                "win_over_global_count": int((ensemble_delta > subset["global_delta"]).sum()),
                "win_over_global_rate": float((ensemble_delta > subset["global_delta"]).sum() / max(1, len(subset))),
                "win_over_rep_count": int(((ensemble_delta > subset["rep_delta"]) & rep_available).sum()),
                "win_over_rep_rate": float((((ensemble_delta > subset["rep_delta"]) & rep_available).sum()) / max(1, int(rep_available.sum()))),
                "win_over_fixed_hybrid_count": int(((ensemble_delta > subset["fixed_hybrid075_delta"]) & fixed_available).sum()),
                "win_over_fixed_hybrid_rate": float((((ensemble_delta > subset["fixed_hybrid075_delta"]) & fixed_available).sum()) / max(1, int(fixed_available.sum()))),
                "b32_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vit_b32"),
                "b16_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vit_b16"),
                "g14_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vitg14_laion"),
                "drop_dependency_gap_mean": float(subset["drop_dependency_gap"].mean()),
                "stable_retention_sim_mean": float(subset["stable_retention_sim"].mean()),
                "fragile_removed_sim_mean": float(subset["fragile_removed_sim"].mean()),
                "gated_alpha_mean": float(subset["gated_alpha_mean"].mean()),
                "gated_alpha_std": float(subset["gated_alpha_std"].mean()),
                "stable_token_coverage_mean": float(subset["stable_token_coverage"].mean()),
                "fragile_token_coverage_mean": float(subset["fragile_token_coverage"].mean()),
                "stable_fragile_overlap_ratio_mean": float(subset["stable_fragile_overlap_ratio"].mean()),
                "perturb_linf_mean": float(subset["perturb_linf"].mean()),
                "fallback_rate": float(subset["fallback_triggered"].mean()) if "fallback_triggered" in subset else 0.0,
                "nan_count": int(subset.isna().sum().sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("variant").reset_index(drop=True)


def build_sample_comparison(metadata: pd.DataFrame) -> pd.DataFrame:
    df = metadata.copy()
    df["ensemble_delta"] = df.apply(_ensemble_delta, axis=1)
    pivot = df.pivot(index="sample_id", columns="variant", values="ensemble_delta").reset_index()
    result = pd.DataFrame({"sample_id": pivot["sample_id"]})
    for variant, column in VARIANT_COLUMNS.items():
        result[column] = pivot[variant] if variant in pivot else np.nan
    delta_columns = [column for column in VARIANT_COLUMNS.values() if column != "global_delta"]
    result["best_variant"] = result[delta_columns].idxmax(axis=1).map({v: k for k, v in VARIANT_COLUMNS.items()})
    result["gated03_minus_rep"] = result["gated_alpha03_delta"] - result["rep_delta"]
    result["gated05_minus_rep"] = result["gated_alpha05_delta"] - result["rep_delta"]
    result["gated03_minus_fixed"] = result["gated_alpha03_delta"] - result["fixed_hybrid075_delta"]
    result["gated05_minus_fixed"] = result["gated_alpha05_delta"] - result["fixed_hybrid075_delta"]
    return result.sort_values("sample_id").reset_index(drop=True)


def build_report(metadata: pd.DataFrame, summary: pd.DataFrame, run_exit_code: int | None) -> str:
    gated = summary[summary["variant"].str.contains("gated_hybrid", regex=False)]
    rep = summary[summary["variant"] == "satd_margin_rep"].iloc[0]
    fixed = summary[summary["variant"] == "satd_margin_hybrid_linear_alpha075"].iloc[0]
    best_gated = gated.sort_values("ensemble_delta_target_similarity_mean", ascending=False).iloc[0]
    lines = [
        "# Gated Hybrid Report",
        "",
        "## 1. Run Integrity",
        f"- exit code 0: {run_exit_code == 0 if run_exit_code is not None else 'unknown'}",
        f"- metadata rows: {len(metadata)}",
        f"- per-variant sample counts: {metadata.groupby('variant')['sample_id'].nunique().to_dict()}",
        f"- NaN count: {int(metadata.isna().sum().sum())}",
        "",
        "## 2. Gated vs Rep",
        f"- gated hybrid beats rep: {float(best_gated['ensemble_delta_target_similarity_mean']) > float(rep['ensemble_delta_target_similarity_mean'])}",
        "",
        "## 3. Gated vs Fixed Hybrid",
        f"- gated hybrid beats fixed hybrid alpha=0.75: {float(best_gated['ensemble_delta_target_similarity_mean']) > float(fixed['ensemble_delta_target_similarity_mean'])}",
        "",
        "## 4. Alpha Max",
        f"- better alphaMax: {best_gated['alpha_max']:.3f}",
        f"- gated alpha realized mean: {best_gated['gated_alpha_mean']:.6f}",
        f"- gated alpha realized std: {best_gated['gated_alpha_std']:.6f}",
        f"- rep-biased in practice: {float(best_gated['gated_alpha_mean']) < 0.3}",
        "",
        "## 5. Fragile Dependency",
        f"- gated best gap mean: {best_gated['drop_dependency_gap_mean']:.6f}",
        f"- rep gap mean: {rep['drop_dependency_gap_mean']:.6f}",
        f"- gated increases gap vs rep: {float(best_gated['drop_dependency_gap_mean']) > float(rep['drop_dependency_gap_mean'])}",
        "",
        "## 6. Decision",
        f"- recommend switching main method to gated hybrid: {float(best_gated['ensemble_delta_target_similarity_mean']) > float(rep['ensemble_delta_target_similarity_mean'])}",
        f"- if not, keep satd_margin_rep: {float(best_gated['ensemble_delta_target_similarity_mean']) <= float(rep['ensemble_delta_target_similarity_mean'])}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-exit-code", type=int, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    metadata = pd.read_csv(output_dir / "attack_metadata.csv")
    summary = build_summary(metadata)
    samples = build_sample_comparison(metadata)
    report = build_report(metadata, summary, args.run_exit_code)
    summary.to_csv(output_dir / "gated_hybrid_summary.csv", index=False)
    samples.to_csv(output_dir / "gated_hybrid_sample_comparison.csv", index=False)
    (output_dir / "gated_hybrid_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
