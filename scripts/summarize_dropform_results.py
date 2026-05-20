"""Summarize drop-form experiment outputs into CSV tables and a markdown report."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


VARIANT_COLUMNS = {
    "global_only": "global_delta",
    "satd_no_drop_rep": "no_drop_delta",
    "satd_hard_drop_rep_005": "hard_drop_delta",
    "satd_margin_drop_rep_005_delta001": "margin_drop_delta001",
    "satd_margin_drop_rep_005_delta003": "margin_drop_delta003",
    "satd_soft_drop_rep_005_T01": "soft_drop_T01_delta",
    "satd_soft_drop_rep_005_T02": "soft_drop_T02_delta",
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
    values = [float(v) for v in mapping.values()]
    return float(np.mean(values))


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
    no_drop_delta = df[df["variant"] == "satd_no_drop_rep"][["sample_id", "ensemble_delta"]].rename(columns={"ensemble_delta": "no_drop_delta"})
    df = df.merge(global_delta, on="sample_id", how="left")
    df = df.merge(no_drop_delta, on="sample_id", how="left")

    rows = []
    for variant, subset in df.groupby("variant", sort=False):
        ensemble_delta = subset["ensemble_delta"].astype(float)
        win_over_global = (ensemble_delta > subset["global_delta"]).sum()
        no_drop_available = subset["no_drop_delta"].notna()
        win_over_no_drop = ((ensemble_delta > subset["no_drop_delta"]) & no_drop_available).sum()
        rows.append(
            {
                "variant": variant,
                "drop_form": subset["drop_form"].mode().iat[0] if "drop_form" in subset and not subset["drop_form"].mode().empty else "",
                "num_samples": int(len(subset)),
                "ensemble_delta_target_similarity_mean": float(ensemble_delta.mean()),
                "ensemble_delta_target_similarity_std": float(ensemble_delta.std(ddof=0)),
                "ensemble_delta_target_similarity_median": float(ensemble_delta.median()),
                "win_over_global_count": int(win_over_global),
                "win_over_global_rate": float(win_over_global / max(1, len(subset))),
                "win_over_no_drop_count": int(win_over_no_drop),
                "win_over_no_drop_rate": float(win_over_no_drop / max(1, int(no_drop_available.sum()))),
                "b32_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vit_b32"),
                "b16_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vit_b16"),
                "g14_delta_mean": _dict_mean(subset["per_surrogate_delta_target_similarity"], "clip_vitg14_laion"),
                "b32_final_loss_mean": _dict_mean(subset["per_surrogate_global_loss_final"], "clip_vit_b32"),
                "b16_final_loss_mean": _dict_mean(subset["per_surrogate_global_loss_final"], "clip_vit_b16"),
                "g14_final_loss_mean": _dict_mean(subset["per_surrogate_global_loss_final"], "clip_vitg14_laion"),
                "drop_dependency_gap_mean": float(subset["drop_dependency_gap"].mean()),
                "drop_dependency_gap_std": float(subset["drop_dependency_gap"].std(ddof=0)),
                "drop_loss_value_mean": float(subset["drop_loss_value"].mean()),
                "stable_retention_sim_mean": float(subset["stable_retention_sim"].mean()),
                "fragile_removed_sim_mean": float(subset["fragile_removed_sim"].mean()),
                "stable_token_coverage_mean": float(subset["stable_token_coverage"].mean()),
                "fragile_token_coverage_mean": float(subset["fragile_token_coverage"].mean()),
                "stable_fragile_overlap_ratio_mean": float(subset["stable_fragile_overlap_ratio"].mean()),
                "perturb_linf_mean": float(subset["perturb_linf"].mean()),
                "perturb_l2_mean": float(subset["perturb_l2"].mean()),
                "fallback_rate": float(subset["fallback_triggered"].mean()) if "fallback_triggered" in subset else 0.0,
                "nan_count": int(subset.isna().sum().sum()),
            }
        )
    summary = pd.DataFrame(rows)
    return summary.sort_values("variant").reset_index(drop=True)


def build_sample_comparison(metadata: pd.DataFrame) -> pd.DataFrame:
    df = metadata.copy()
    df["ensemble_delta"] = df.apply(_ensemble_delta, axis=1)
    pivot = df.pivot(index="sample_id", columns="variant", values="ensemble_delta").reset_index()
    result = pd.DataFrame({"sample_id": pivot["sample_id"]})
    for variant, column in VARIANT_COLUMNS.items():
        result[column] = pivot[variant] if variant in pivot else np.nan

    delta_columns = [column for column in VARIANT_COLUMNS.values() if column != "global_delta"]
    result["best_variant"] = result[delta_columns].idxmax(axis=1).map({v: k for k, v in VARIANT_COLUMNS.items()})
    result["best_delta"] = result[delta_columns].max(axis=1)
    result["hard_minus_no_drop"] = result["hard_drop_delta"] - result["no_drop_delta"]
    result["margin001_minus_no_drop"] = result["margin_drop_delta001"] - result["no_drop_delta"]
    result["margin003_minus_no_drop"] = result["margin_drop_delta003"] - result["no_drop_delta"]
    result["softT01_minus_no_drop"] = result["soft_drop_T01_delta"] - result["no_drop_delta"]
    result["softT02_minus_no_drop"] = result["soft_drop_T02_delta"] - result["no_drop_delta"]
    result["best_minus_global"] = result["best_delta"] - result["global_delta"]
    result["whether_best_beats_global"] = result["best_delta"] > result["global_delta"]
    return result.sort_values("sample_id").reset_index(drop=True)


def build_report(metadata: pd.DataFrame, summary: pd.DataFrame, samples: pd.DataFrame, run_exit_code: int | None) -> str:
    metadata_local = metadata.copy()
    if "ensemble_delta" not in metadata_local.columns:
        metadata_local["ensemble_delta"] = metadata_local.apply(_ensemble_delta, axis=1)
    variant_counts = metadata_local.groupby("variant")["sample_id"].nunique().to_dict()
    metadata_rows = len(metadata_local)
    nan_total = int(metadata_local.isna().sum().sum())
    fallback_count = int(metadata_local["fallback_triggered"].sum()) if "fallback_triggered" in metadata_local else 0
    overlap_ok = bool(np.allclose(summary["stable_fragile_overlap_ratio_mean"].fillna(0.0), 0.0))
    coverage_ok = bool(
        np.allclose(summary["stable_token_coverage_mean"].fillna(0.0), 0.3, atol=0.02)
        and np.allclose(summary["fragile_token_coverage_mean"].fillna(0.0), 0.3, atol=0.02)
    )
    hard = summary[summary["variant"] == "satd_hard_drop_rep_005"]
    no_drop = summary[summary["variant"] == "satd_no_drop_rep"]
    global_only = summary[summary["variant"] == "global_only"]
    margin = summary[summary["variant"].isin(["satd_margin_drop_rep_005_delta001", "satd_margin_drop_rep_005_delta003"])]
    soft = summary[summary["variant"].isin(["satd_soft_drop_rep_005_T01", "satd_soft_drop_rep_005_T02"])]
    satd_only = summary[summary["variant"] != "global_only"]
    best_mean = satd_only.sort_values("ensemble_delta_target_similarity_mean", ascending=False).iloc[0]
    best_median = satd_only.sort_values("ensemble_delta_target_similarity_median", ascending=False).iloc[0]
    best_win_global = satd_only.sort_values("win_over_global_rate", ascending=False).iloc[0]
    best_win_no_drop = satd_only.sort_values("win_over_no_drop_rate", ascending=False).iloc[0]
    margin_best = margin.sort_values("ensemble_delta_target_similarity_mean", ascending=False).iloc[0] if not margin.empty else None
    soft_best = soft.sort_values("ensemble_delta_target_similarity_mean", ascending=False).iloc[0] if not soft.empty else None
    soft_volatility = {}
    for variant in ["satd_soft_drop_rep_005_T01", "satd_soft_drop_rep_005_T02"]:
        subset = metadata.loc[metadata["variant"] == variant, "drop_dependency_gap"]
        if len(subset):
            soft_volatility[variant] = float(subset.std(ddof=0))

    recommendation = "no-drop"
    if best_mean["variant"] == "satd_hard_drop_rep_005":
        recommendation = "hard"
    elif best_mean["variant"].startswith("satd_margin_drop"):
        recommendation = "margin"
    elif best_mean["variant"].startswith("satd_soft_drop"):
        recommendation = "soft"

    proceed_stability = (
        best_mean["win_over_global_rate"] >= 0.7
        and best_mean["ensemble_delta_target_similarity_mean"] > float(no_drop["ensemble_delta_target_similarity_mean"].iloc[0])
        and best_mean["drop_dependency_gap_mean"] <= float(no_drop["drop_dependency_gap_mean"].iloc[0]) + 0.02
        and overlap_ok
        and coverage_ok
    )

    lines = [
        "# Drop Form Report",
        "",
        "## 1. Run Integrity",
        f"- exit code 0: {run_exit_code == 0 if run_exit_code is not None else 'unknown'}",
        f"- metadata rows: {metadata_rows}",
        f"- per-variant sample counts: {variant_counts}",
        f"- NaN count: {nan_total}",
        f"- fallback count: {fallback_count}",
        f"- overlap zero throughout: {overlap_ok}",
        f"- stable/fragile coverage close to 0.3: {coverage_ok}",
        f"- OOM / shape mismatch: {'not detected from metadata' if nan_total == 0 else 'check logs'}",
        "",
        "## 2. Best Drop Form",
        f"- highest mean delta: {best_mean['variant']} ({best_mean['ensemble_delta_target_similarity_mean']:.6f})",
        f"- highest median delta: {best_median['variant']} ({best_median['ensemble_delta_target_similarity_median']:.6f})",
        f"- best win over global: {best_win_global['variant']} ({best_win_global['win_over_global_rate']:.3f})",
        f"- best win over no_drop: {best_win_no_drop['variant']} ({best_win_no_drop['win_over_no_drop_rate']:.3f})",
        "",
        "## 3. Hard Drop",
        f"- hard_drop > no_drop: {float(hard['ensemble_delta_target_similarity_mean'].iloc[0]) > float(no_drop['ensemble_delta_target_similarity_mean'].iloc[0]) if not hard.empty and not no_drop.empty else 'n/a'}",
        f"- hard_drop > global: {float(hard['ensemble_delta_target_similarity_mean'].iloc[0]) > float(global_only['ensemble_delta_target_similarity_mean'].iloc[0]) if not hard.empty and not global_only.empty else 'n/a'}",
        "",
        "## 4. Margin Drop",
        f"- best margin variant: {margin_best['variant']} ({margin_best['ensemble_delta_target_similarity_mean']:.6f})" if margin_best is not None else "- best margin variant: n/a",
        f"- margin beats hard_drop: {float(margin_best['ensemble_delta_target_similarity_mean']) > float(hard['ensemble_delta_target_similarity_mean'].iloc[0]) if margin_best is not None and not hard.empty else 'n/a'}",
        f"- delta=0.01 better than 0.03: {margin_best['variant'] == 'satd_margin_drop_rep_005_delta001' if margin_best is not None else 'n/a'}",
        "",
        "## 5. Soft Drop",
        f"- best soft variant: {soft_best['variant']} ({soft_best['ensemble_delta_target_similarity_mean']:.6f})" if soft_best is not None else "- best soft variant: n/a",
        f"- T=0.1 better than T=0.2: {soft_best['variant'] == 'satd_soft_drop_rep_005_T01' if soft_best is not None else 'n/a'}",
        f"- soft sample-level volatility (std of delta): T01={float(metadata_local.loc[metadata_local['variant']=='satd_soft_drop_rep_005_T01','ensemble_delta'].std(ddof=0)) if (metadata_local['variant']=='satd_soft_drop_rep_005_T01').any() else float('nan'):.6f}, T02={float(metadata_local.loc[metadata_local['variant']=='satd_soft_drop_rep_005_T02','ensemble_delta'].std(ddof=0)) if (metadata_local['variant']=='satd_soft_drop_rep_005_T02').any() else float('nan'):.6f}",
        "",
        "## 6. Fragile Dependency Gap",
        f"- no_drop gap mean: {float(no_drop['drop_dependency_gap_mean'].iloc[0]) if not no_drop.empty else float('nan'):.6f}",
        f"- best gap mean: {best_mean['drop_dependency_gap_mean']:.6f}",
        f"- best method controls gap vs no_drop: {best_mean['drop_dependency_gap_mean'] <= float(no_drop['drop_dependency_gap_mean'].iloc[0]) + 0.02 if not no_drop.empty else 'n/a'}",
        f"- note: high delta with high gap still implies fragile reliance; inspect variants where gap exceeds no_drop by >0.02.",
        "",
        "## 7. Recommendation",
        f"- recommended main drop form: {recommendation}",
        "",
        "## 8. Stage-2 Decision",
        f"- proceed to stability proxy comparison: {proceed_stability}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-exit-code", type=int, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    metadata_path = output_dir / "attack_metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")

    metadata = pd.read_csv(metadata_path)
    summary = build_summary(metadata)
    samples = build_sample_comparison(metadata)
    report = build_report(metadata, summary, samples, args.run_exit_code)

    summary.to_csv(output_dir / "dropform_summary.csv", index=False)
    samples.to_csv(output_dir / "dropform_sample_comparison.csv", index=False)
    (output_dir / "dropform_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
