"""Summarize stability-proxy experiment outputs into CSV tables and a markdown report."""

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
    "satd_margin_hybrid_linear_alpha025": "hybrid_linear_025_delta",
    "satd_margin_hybrid_linear_alpha05": "hybrid_linear_05_delta",
    "satd_margin_hybrid_linear_alpha075": "hybrid_linear_075_delta",
    "satd_margin_hybrid_rank_alpha05": "hybrid_rank_05_delta",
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
    df = df.merge(global_delta, on="sample_id", how="left")
    df = df.merge(rep_delta, on="sample_id", how="left")

    rows = []
    for variant, subset in df.groupby("variant", sort=False):
        ensemble_delta = subset["ensemble_delta"].astype(float)
        rep_available = subset["rep_delta"].notna()
        rows.append(
            {
                "variant": variant,
                "stability_mode": subset["stability_mode"].mode().iat[0] if not subset["stability_mode"].mode().empty else "",
                "hybrid_alpha": float(subset["hybrid_alpha"].mean()) if "hybrid_alpha" in subset else 0.0,
                "num_samples": int(len(subset)),
                "ensemble_delta_target_similarity_mean": float(ensemble_delta.mean()),
                "ensemble_delta_target_similarity_std": float(ensemble_delta.std(ddof=0)),
                "ensemble_delta_target_similarity_median": float(ensemble_delta.median()),
                "win_over_global_count": int((ensemble_delta > subset["global_delta"]).sum()),
                "win_over_global_rate": float((ensemble_delta > subset["global_delta"]).sum() / max(1, len(subset))),
                "win_over_rep_count": int(((ensemble_delta > subset["rep_delta"]) & rep_available).sum()),
                "win_over_rep_rate": float((((ensemble_delta > subset["rep_delta"]) & rep_available).sum()) / max(1, int(rep_available.sum()))),
                "b32_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vit_b32"),
                "b16_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vit_b16"),
                "g14_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vitg14_laion"),
                "b32_final_loss_mean": _dict_mean(subset["per_surrogate_global_loss_final"], "clip_vit_b32"),
                "b16_final_loss_mean": _dict_mean(subset["per_surrogate_global_loss_final"], "clip_vit_b16"),
                "g14_final_loss_mean": _dict_mean(subset["per_surrogate_global_loss_final"], "clip_vitg14_laion"),
                "drop_dependency_gap_mean": float(subset["drop_dependency_gap"].mean()),
                "drop_loss_value_mean": float(subset["drop_loss_value"].mean()),
                "stable_retention_sim_mean": float(subset["stable_retention_sim"].mean()),
                "fragile_removed_sim_mean": float(subset["fragile_removed_sim"].mean()),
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
    result["best_minus_global"] = result[delta_columns].max(axis=1) - result["global_delta"]
    result["grad_minus_rep"] = result["grad_delta"] - result["rep_delta"]
    result["hybrid05_minus_rep"] = result["hybrid_linear_05_delta"] - result["rep_delta"]
    result["hybridrank_minus_rep"] = result["hybrid_rank_05_delta"] - result["rep_delta"]
    return result.sort_values("sample_id").reset_index(drop=True)


def build_report(metadata: pd.DataFrame, summary: pd.DataFrame, run_exit_code: int | None) -> str:
    metadata_local = metadata.copy()
    metadata_local["ensemble_delta"] = metadata_local.apply(_ensemble_delta, axis=1)
    variant_counts = metadata_local.groupby("variant")["sample_id"].nunique().to_dict()
    best = summary[summary["variant"] != "global_only"].sort_values("ensemble_delta_target_similarity_mean", ascending=False).iloc[0]
    rep = summary[summary["variant"] == "satd_margin_rep"].iloc[0]
    grad = summary[summary["variant"] == "satd_margin_grad"].iloc[0]
    hybrid_linear = summary[summary["variant"].str.contains("hybrid_linear", regex=False)]
    hybrid_rank = summary[summary["variant"] == "satd_margin_hybrid_rank_alpha05"].iloc[0]
    hybrid_linear_best = hybrid_linear.sort_values("ensemble_delta_target_similarity_mean", ascending=False).iloc[0]
    best_mode = str(best["stability_mode"])
    recommendation = "rep"
    if best_mode == "gradient_consistency":
        recommendation = "grad"
    elif best_mode == "hybrid_linear":
        recommendation = "hybrid-linear"
    elif best_mode == "hybrid_rank":
        recommendation = "hybrid-rank"

    lines = [
        "# Proxy Report",
        "",
        "## 1. Run Integrity",
        f"- exit code 0: {run_exit_code == 0 if run_exit_code is not None else 'unknown'}",
        f"- metadata rows: {len(metadata_local)}",
        f"- per-variant sample counts: {variant_counts}",
        f"- NaN count: {int(metadata_local.isna().sum().sum())}",
        f"- overlap zero throughout: {bool(np.allclose(summary['stable_fragile_overlap_ratio_mean'].fillna(0.0), 0.0))}",
        "",
        "## 2. Best Proxy",
        f"- best stability proxy: {best['variant']} ({best['ensemble_delta_target_similarity_mean']:.6f})",
        "",
        "## 3. Rep vs Grad",
        f"- rep stronger than grad: {float(rep['ensemble_delta_target_similarity_mean']) > float(grad['ensemble_delta_target_similarity_mean'])}",
        "",
        "## 4. Hybrid",
        f"- best hybrid-linear variant: {hybrid_linear_best['variant']} ({hybrid_linear_best['ensemble_delta_target_similarity_mean']:.6f})",
        f"- hybrid beats rep: {float(best['ensemble_delta_target_similarity_mean']) > float(rep['ensemble_delta_target_similarity_mean'])}",
        f"- hybrid beats grad: {float(best['ensemble_delta_target_similarity_mean']) > float(grad['ensemble_delta_target_similarity_mean'])}",
        "",
        "## 5. Hybrid Rank vs Linear",
        f"- hybrid-rank more stable than hybrid-linear(best std): {float(hybrid_rank['ensemble_delta_target_similarity_std']) < float(hybrid_linear_best['ensemble_delta_target_similarity_std'])}",
        f"- hybrid-rank better mean than hybrid-linear(best): {float(hybrid_rank['ensemble_delta_target_similarity_mean']) > float(hybrid_linear_best['ensemble_delta_target_similarity_mean'])}",
        "",
        "## 6. Decision",
        f"- best proxy win_over_global_rate >= 0.7: {float(best['win_over_global_rate']) >= 0.7}",
        f"- recommended main proxy: {recommendation}",
        f"- proceed to Stage C control quality: {float(best['win_over_global_rate']) >= 0.7 and float(best['ensemble_delta_target_similarity_mean']) >= float(rep['ensemble_delta_target_similarity_mean'])}",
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
    summary.to_csv(output_dir / "proxy_summary.csv", index=False)
    samples.to_csv(output_dir / "proxy_sample_comparison.csv", index=False)
    (output_dir / "proxy_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
