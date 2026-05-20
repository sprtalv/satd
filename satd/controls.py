"""Control mask generation for SATD ablations."""

from __future__ import annotations

import logging

import torch

from satd.masks import topk_binary_mask


def random_split_masks(stable_mask: torch.Tensor, fragile_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate disjoint random masks with matched counts."""
    batch_size, num_tokens = stable_mask.shape
    stable_counts = (stable_mask > 0).sum(dim=1)
    fragile_counts = (fragile_mask > 0).sum(dim=1)
    stable_out = torch.zeros_like(stable_mask)
    fragile_out = torch.zeros_like(fragile_mask)
    for batch_index in range(batch_size):
        permutation = torch.randperm(num_tokens, device=stable_mask.device)
        stable_k = int(stable_counts[batch_index].item())
        fragile_k = int(fragile_counts[batch_index].item())
        stable_idx = permutation[:stable_k]
        fragile_idx = permutation[stable_k:stable_k + fragile_k]
        stable_out[batch_index, stable_idx] = 1.0
        fragile_out[batch_index, fragile_idx] = 1.0
    return stable_out, fragile_out


def shuffled_stability_scores(stability_scores: torch.Tensor) -> torch.Tensor:
    """Shuffle stability scores along token dimension."""
    shuffled = []
    for row in stability_scores:
        indices = torch.randperm(row.numel(), device=row.device)
        shuffled.append(row[indices])
    return torch.stack(shuffled, dim=0)


def _count_sum_hist(scores: torch.Tensor, mask: torch.Tensor, bin_edges: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = (mask > 0).sum().to(dtype=scores.dtype)
    contribution_sum = torch.sum(scores * mask)
    selected = scores[mask > 0]
    if selected.numel() == 0:
        hist = torch.zeros(bin_edges.numel() - 1, device=scores.device, dtype=scores.dtype)
    else:
        hist = torch.histc(selected, bins=bin_edges.numel() - 1, min=float(bin_edges[0].item()), max=float(bin_edges[-1].item()))
        hist = hist / hist.sum().clamp_min(1e-8)
    return count, contribution_sum, hist


def _bin_indices(scores: torch.Tensor, num_bins: int) -> list[torch.Tensor]:
    edges = torch.linspace(0.0, 1.0, steps=num_bins + 1, device=scores.device, dtype=scores.dtype)
    indices_per_bin: list[torch.Tensor] = []
    for bin_index in range(num_bins):
        left = edges[bin_index]
        right = edges[bin_index + 1]
        if bin_index == num_bins - 1:
            mask = (scores >= left) & (scores <= right)
        else:
            mask = (scores >= left) & (scores < right)
        indices_per_bin.append(torch.nonzero(mask, as_tuple=False).flatten())
    return indices_per_bin


def _reference_bin_counts(scores: torch.Tensor, reference_mask: torch.Tensor, num_bins: int) -> list[int]:
    indices_per_bin = _bin_indices(scores, num_bins)
    counts = []
    for bin_indices in indices_per_bin:
        if bin_indices.numel() == 0:
            counts.append(0)
        else:
            counts.append(int((reference_mask[bin_indices] > 0).sum().item()))
    return counts


def _select_with_bin_counts(
    scores: torch.Tensor,
    stable_ref: torch.Tensor,
    fragile_ref: torch.Tensor,
    num_bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices_per_bin = _bin_indices(scores, num_bins)
    stable_counts = _reference_bin_counts(scores, stable_ref, num_bins)
    fragile_counts = _reference_bin_counts(scores, fragile_ref, num_bins)
    stable_mask = torch.zeros_like(scores)
    fragile_mask = torch.zeros_like(scores)
    for bin_indices, stable_need, fragile_need in zip(indices_per_bin, stable_counts, fragile_counts):
        if stable_need + fragile_need > bin_indices.numel():
            raise RuntimeError(
                f"Requested stable+fragile bin count exceeds availability: need={stable_need + fragile_need}, available={bin_indices.numel()}"
            )
        if bin_indices.numel() == 0:
            continue
        order = torch.randperm(bin_indices.numel(), device=scores.device)
        shuffled = bin_indices[order]
        if stable_need > 0:
            stable_mask[shuffled[:stable_need]] = 1.0
        if fragile_need > 0:
            fragile_start = stable_need
            fragile_mask[shuffled[fragile_start:fragile_start + fragile_need]] = 1.0
    return stable_mask, fragile_mask


def _diagnostic_record(
    variant: str,
    mask_name: str,
    stable_mask: torch.Tensor,
    fragile_mask: torch.Tensor,
    satd_stable_mask: torch.Tensor,
    satd_fragile_mask: torch.Tensor,
    scores: torch.Tensor,
    contribution_hist_l1: float,
    matching_failure: bool,
) -> dict:
    bin_edges = torch.linspace(0.0, 1.0, steps=11, device=scores.device, dtype=scores.dtype)
    stable_count, stable_sum, _ = _count_sum_hist(scores, stable_mask, bin_edges)
    fragile_count, fragile_sum, _ = _count_sum_hist(scores, fragile_mask, bin_edges)
    satd_stable_count, satd_stable_sum, satd_stable_hist = _count_sum_hist(scores, satd_stable_mask, bin_edges)
    satd_fragile_count, satd_fragile_sum, satd_fragile_hist = _count_sum_hist(scores, satd_fragile_mask, bin_edges)
    total_sum = stable_sum + fragile_sum
    satd_total_sum = satd_stable_sum + satd_fragile_sum
    stable_rel_error = float(torch.abs(stable_sum - satd_stable_sum).div(satd_stable_sum.abs().clamp_min(1e-8)).item())
    fragile_rel_error = float(torch.abs(fragile_sum - satd_fragile_sum).div(satd_fragile_sum.abs().clamp_min(1e-8)).item())
    total_rel_error = float(torch.abs(total_sum - satd_total_sum).div(satd_total_sum.abs().clamp_min(1e-8)).item())
    return {
        "variant": variant,
        "mask_name": mask_name,
        "candidate_pool_size": int(scores.numel()),
        "stable_count": int(stable_count.item()),
        "fragile_count": int(fragile_count.item()),
        "selected_stable_count": int(stable_count.item()),
        "selected_fragile_count": int(fragile_count.item()),
        "satd_stable_count": int(satd_stable_count.item()),
        "satd_fragile_count": int(satd_fragile_count.item()),
        "stable_contribution_sum": float(stable_sum.item()),
        "fragile_contribution_sum": float(fragile_sum.item()),
        "satd_stable_contribution_sum": float(satd_stable_sum.item()),
        "satd_fragile_contribution_sum": float(satd_fragile_sum.item()),
        "stable_contribution_rel_error": stable_rel_error,
        "fragile_contribution_rel_error": fragile_rel_error,
        "total_contribution_rel_error": total_rel_error,
        "stable_hist_l1": float(contribution_hist_l1),
        "fragile_hist_l1": float(contribution_hist_l1),
        "contribution_hist_l1": float(contribution_hist_l1),
        "matching_failure": bool(matching_failure),
        "matching_failure_reason": "" if not matching_failure else "matching_failure",
        "num_random_trials_used": 0,
        "num_swap_iters_used": 0,
        "final_matching_objective": float(total_rel_error + contribution_hist_l1),
        "satd_stable_hist_mass": float(satd_stable_hist.sum().item()),
        "satd_fragile_hist_mass": float(satd_fragile_hist.sum().item()),
    }


def _candidate_objective(
    scores: torch.Tensor,
    mask: torch.Tensor,
    desired_sum: torch.Tensor,
    desired_hist: torch.Tensor | None,
    bin_edges: torch.Tensor,
    sum_weight: float,
    hist_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    contribution_sum = torch.sum(scores * mask)
    rel_error = torch.abs(contribution_sum - desired_sum) / desired_sum.abs().clamp_min(1e-8)
    if desired_hist is None:
        hist_l1 = torch.tensor(0.0, device=scores.device, dtype=scores.dtype)
    else:
        selected = scores[mask > 0]
        if selected.numel() == 0:
            hist = torch.zeros_like(desired_hist)
        else:
            hist = torch.histc(selected, bins=bin_edges.numel() - 1, min=float(bin_edges[0].item()), max=float(bin_edges[-1].item()))
            hist = hist / hist.sum().clamp_min(1e-8)
        hist_l1 = torch.abs(hist - desired_hist).sum()
    objective = sum_weight * rel_error + hist_weight * hist_l1
    return objective, rel_error, hist_l1


def _matched_mask_single(
    scores: torch.Tensor,
    allowed_mask: torch.Tensor,
    reference_mask: torch.Tensor,
    num_random_trials: int,
    match_distribution: bool,
) -> tuple[torch.Tensor, dict]:
    allowed_indices = torch.nonzero(allowed_mask > 0, as_tuple=False).flatten()
    target_count = int((reference_mask > 0).sum().item())
    if target_count > allowed_indices.numel():
        raise RuntimeError(f"Requested count {target_count} exceeds allowed pool size {allowed_indices.numel()}.")
    desired_sum = torch.sum(scores * reference_mask)
    bin_edges = torch.linspace(0.0, 1.0, steps=11, device=scores.device, dtype=scores.dtype)
    desired_hist = None
    if match_distribution:
        selected = scores[reference_mask > 0]
        desired_hist = torch.histc(selected, bins=10, min=0.0, max=1.0)
        desired_hist = desired_hist / desired_hist.sum().clamp_min(1e-8)

    best_mask = None
    best_objective = None
    best_rel_error = None
    best_hist_l1 = None
    sum_weight = 1.0
    hist_weight = 0.25 if match_distribution else 0.0
    for _ in range(max(1, num_random_trials)):
        subset = allowed_indices[torch.randperm(allowed_indices.numel(), device=scores.device)[:target_count]]
        mask = torch.zeros_like(scores)
        mask[subset] = 1.0
        objective, rel_error, hist_l1 = _candidate_objective(scores, mask, desired_sum, desired_hist, bin_edges, sum_weight, hist_weight)
        if best_objective is None or objective < best_objective:
            best_mask = mask
            best_objective = objective
            best_rel_error = rel_error
            best_hist_l1 = hist_l1

    current_mask = best_mask.clone()
    current_objective = best_objective
    current_rel_error = best_rel_error
    current_hist_l1 = best_hist_l1
    max_swaps = min(512, max(64, scores.numel() // 2))
    for _ in range(max_swaps):
        selected = torch.nonzero(current_mask > 0, as_tuple=False).flatten()
        unselected = allowed_indices[current_mask[allowed_indices] <= 0]
        if selected.numel() == 0 or unselected.numel() == 0:
            break
        remove_pos = selected[torch.randint(selected.numel(), (1,), device=scores.device).item()]
        add_pos = unselected[torch.randint(unselected.numel(), (1,), device=scores.device).item()]
        candidate = current_mask.clone()
        candidate[remove_pos] = 0.0
        candidate[add_pos] = 1.0
        objective, rel_error, hist_l1 = _candidate_objective(scores, candidate, desired_sum, desired_hist, bin_edges, sum_weight, hist_weight)
        if objective + 1e-12 < current_objective:
            current_mask = candidate
            current_objective = objective
            current_rel_error = rel_error
            current_hist_l1 = hist_l1
    return current_mask, {
        "relative_error": float(current_rel_error.item()),
        "hist_l1": float(current_hist_l1.item()),
        "target_sum": float(desired_sum.item()),
    }


def _build_matched_pair(
    contribution_scores: torch.Tensor,
    satd_stable_mask: torch.Tensor,
    satd_fragile_mask: torch.Tensor,
    variant: str,
    num_random_trials: int = 128,
    match_distribution: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    batch_size, _ = contribution_scores.shape
    stable_masks = []
    fragile_masks = []
    diagnostics = []
    for batch_index in range(batch_size):
        scores = contribution_scores[batch_index]
        stable_ref = satd_stable_mask[batch_index]
        fragile_ref = satd_fragile_mask[batch_index]
        num_bins = 20 if match_distribution else 10
        stable_mask, fragile_mask = _select_with_bin_counts(scores, stable_ref, fragile_ref, num_bins=num_bins)
        overlap = bool(((stable_mask > 0) & (fragile_mask > 0)).any().item())
        stable_sum = torch.sum(scores * stable_mask)
        fragile_sum = torch.sum(scores * fragile_mask)
        stable_ref_sum = torch.sum(scores * stable_ref)
        fragile_ref_sum = torch.sum(scores * fragile_ref)
        stable_rel = float(torch.abs(stable_sum - stable_ref_sum).div(stable_ref_sum.abs().clamp_min(1e-8)).item())
        fragile_rel = float(torch.abs(fragile_sum - fragile_ref_sum).div(fragile_ref_sum.abs().clamp_min(1e-8)).item())
        total_rel = float(
            torch.abs((stable_sum + fragile_sum) - (stable_ref_sum + fragile_ref_sum))
            .div((stable_ref_sum + fragile_ref_sum).abs().clamp_min(1e-8))
            .item()
        )
        stable_hist = _reference_bin_counts(scores, stable_mask, 20)
        satd_stable_hist = _reference_bin_counts(scores, stable_ref, 20)
        fragile_hist = _reference_bin_counts(scores, fragile_mask, 20)
        satd_fragile_hist = _reference_bin_counts(scores, fragile_ref, 20)
        stable_hist_l1 = float(sum(abs(a - b) for a, b in zip(stable_hist, satd_stable_hist)) / max(1, sum(satd_stable_hist)))
        fragile_hist_l1 = float(sum(abs(a - b) for a, b in zip(fragile_hist, satd_fragile_hist)) / max(1, sum(satd_fragile_hist)))
        hist_l1 = 0.5 * (stable_hist_l1 + fragile_hist_l1)
        matching_failure = (
            total_rel > 0.10
            or overlap
            or ((stable_mask > 0).sum().item() != (stable_ref > 0).sum().item())
            or ((fragile_mask > 0).sum().item() != (fragile_ref > 0).sum().item())
        )
        failure_reason = []
        if total_rel > 0.10:
            failure_reason.append("total_rel_error>0.10")
        if overlap:
            failure_reason.append("overlap")
        if (stable_mask > 0).sum().item() != (stable_ref > 0).sum().item():
            failure_reason.append("stable_count_mismatch")
        if (fragile_mask > 0).sum().item() != (fragile_ref > 0).sum().item():
            failure_reason.append("fragile_count_mismatch")
        if matching_failure:
            logging.warning(
                "%s matching failure on batch=%d: stable_rel=%.6f fragile_rel=%.6f total_rel=%.6f overlap=%s",
                variant,
                batch_index,
                stable_rel,
                fragile_rel,
                total_rel,
                overlap,
            )
        diagnostics.append(
            _diagnostic_record(
                variant=variant,
                mask_name="stable",
                stable_mask=stable_mask,
                fragile_mask=fragile_mask,
                satd_stable_mask=stable_ref,
                satd_fragile_mask=fragile_ref,
                scores=scores,
                contribution_hist_l1=hist_l1,
                matching_failure=matching_failure,
            )
        )
        diagnostics[-1]["stable_hist_l1"] = stable_hist_l1
        diagnostics[-1]["fragile_hist_l1"] = fragile_hist_l1
        diagnostics[-1]["matching_failure_reason"] = "|".join(failure_reason)
        diagnostics[-1]["num_random_trials_used"] = int(max(1, num_random_trials))
        diagnostics[-1]["num_swap_iters_used"] = 0
        diagnostics[-1]["final_matching_objective"] = float(total_rel + hist_l1)
        diagnostics.append(
            _diagnostic_record(
                variant=variant,
                mask_name="fragile",
                stable_mask=stable_mask,
                fragile_mask=fragile_mask,
                satd_stable_mask=stable_ref,
                satd_fragile_mask=fragile_ref,
                scores=scores,
                contribution_hist_l1=hist_l1,
                matching_failure=matching_failure,
            )
        )
        diagnostics[-1]["stable_hist_l1"] = stable_hist_l1
        diagnostics[-1]["fragile_hist_l1"] = fragile_hist_l1
        diagnostics[-1]["matching_failure_reason"] = "|".join(failure_reason)
        diagnostics[-1]["num_random_trials_used"] = int(max(1, num_random_trials))
        diagnostics[-1]["num_swap_iters_used"] = 0
        diagnostics[-1]["final_matching_objective"] = float(total_rel + hist_l1)
        stable_masks.append(stable_mask)
        fragile_masks.append(fragile_mask)
    return torch.stack(stable_masks, dim=0), torch.stack(fragile_masks, dim=0), diagnostics


def count_matched_masks(
    satd_stable_mask: torch.Tensor,
    satd_fragile_mask: torch.Tensor,
    variant: str = "count_matched",
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    stable_mask, fragile_mask = random_split_masks(satd_stable_mask, satd_fragile_mask)
    diagnostics = []
    dummy_scores = torch.zeros_like(satd_stable_mask)
    for batch_index in range(satd_stable_mask.shape[0]):
        diagnostics.append(
            _diagnostic_record(
                variant=variant,
                mask_name="stable",
                stable_mask=stable_mask[batch_index],
                fragile_mask=fragile_mask[batch_index],
                satd_stable_mask=satd_stable_mask[batch_index],
                satd_fragile_mask=satd_fragile_mask[batch_index],
                scores=dummy_scores[batch_index],
                contribution_hist_l1=0.0,
                matching_failure=False,
            )
        )
        diagnostics.append(
            _diagnostic_record(
                variant=variant,
                mask_name="fragile",
                stable_mask=stable_mask[batch_index],
                fragile_mask=fragile_mask[batch_index],
                satd_stable_mask=satd_stable_mask[batch_index],
                satd_fragile_mask=satd_fragile_mask[batch_index],
                scores=dummy_scores[batch_index],
                contribution_hist_l1=0.0,
                matching_failure=False,
            )
        )
    return stable_mask, fragile_mask, diagnostics


def contribution_sum_matched_masks(
    contribution_scores: torch.Tensor,
    satd_stable_mask: torch.Tensor,
    satd_fragile_mask: torch.Tensor,
    num_random_trials: int = 128,
    variant: str = "contribution_sum_matched",
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    return _build_matched_pair(
        contribution_scores=contribution_scores,
        satd_stable_mask=satd_stable_mask,
        satd_fragile_mask=satd_fragile_mask,
        variant=variant,
        num_random_trials=num_random_trials,
        match_distribution=False,
    )


def contribution_distribution_matched_masks(
    contribution_scores: torch.Tensor,
    satd_stable_mask: torch.Tensor,
    satd_fragile_mask: torch.Tensor,
    num_random_trials: int = 128,
    variant: str = "contribution_distribution_matched",
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    return _build_matched_pair(
        contribution_scores=contribution_scores,
        satd_stable_mask=satd_stable_mask,
        satd_fragile_mask=satd_fragile_mask,
        variant=variant,
        num_random_trials=num_random_trials,
        match_distribution=True,
    )


def contribution_matched_mask(
    contribution_scores: torch.Tensor,
    reference_mask: torch.Tensor,
    coverage: float,
    num_random_trials: int = 128,
) -> tuple[torch.Tensor, dict]:
    """Legacy single-mask contribution matcher kept for backward compatibility."""
    target_sum = torch.sum(contribution_scores * reference_mask, dim=1)
    batch_size, num_tokens = contribution_scores.shape
    k = max(1, int(round(num_tokens * coverage)))
    best_masks = []
    best_sums = []
    best_errors = []
    greedy_max_swaps = min(256, max(32, num_tokens // 2))

    def _single_swap_refine(scores: torch.Tensor, desired_sum: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current_mask = mask.clone()
        current_sum = torch.sum(scores * current_mask)
        current_abs_error = torch.abs(current_sum - desired_sum)
        for _ in range(greedy_max_swaps):
            selected = torch.nonzero(current_mask > 0, as_tuple=False).flatten()
            unselected = torch.nonzero(current_mask <= 0, as_tuple=False).flatten()
            if selected.numel() == 0 or unselected.numel() == 0:
                break
            selected_vals = scores[selected]
            unselected_vals = scores[unselected]
            candidate_sums = current_sum - selected_vals.unsqueeze(1) + unselected_vals.unsqueeze(0)
            candidate_errors = torch.abs(candidate_sums - desired_sum)
            best_index = torch.argmin(candidate_errors)
            best_candidate_error = candidate_errors.view(-1)[best_index]
            if best_candidate_error + 1e-12 >= current_abs_error:
                break
            src_idx = int(best_index // unselected.numel())
            dst_idx = int(best_index % unselected.numel())
            remove_pos = int(selected[src_idx].item())
            add_pos = int(unselected[dst_idx].item())
            current_mask[remove_pos] = 0.0
            current_mask[add_pos] = 1.0
            current_sum = candidate_sums[src_idx, dst_idx]
            current_abs_error = best_candidate_error
        return current_mask, current_sum, current_abs_error

    for batch_index in range(batch_size):
        scores = contribution_scores[batch_index]
        desired_sum = target_sum[batch_index]
        best_mask = None
        best_sum = None
        best_abs_error = None
        for _trial in range(max(1, num_random_trials)):
            indices = torch.randperm(num_tokens, device=scores.device)[:k]
            mask = torch.zeros_like(scores)
            mask.scatter_(0, indices, 1.0)
            mask_sum = torch.sum(scores * mask)
            abs_error = torch.abs(mask_sum - desired_sum)
            if best_abs_error is None or abs_error < best_abs_error:
                best_mask = mask
                best_sum = mask_sum
                best_abs_error = abs_error
        best_mask, best_sum, best_abs_error = _single_swap_refine(scores, desired_sum, best_mask)
        best_masks.append(best_mask)
        best_sums.append(best_sum)
        best_errors.append(best_abs_error / desired_sum.clamp_min(1e-8))

    mask = torch.stack(best_masks, dim=0)
    matched_sum = torch.stack(best_sums, dim=0)
    relative_error = torch.stack(best_errors, dim=0).mean().item()
    if relative_error > 0.1:
        logging.warning(
            "High contribution-matched relative error: %.6f with num_random_trials=%d",
            relative_error,
            int(max(1, num_random_trials)),
        )
    diagnostics = {
        "contribution_target_sum": target_sum.mean().item(),
        "contribution_matched_sum": matched_sum.mean().item(),
        "relative_matching_error": relative_error,
        "contribution_matched_error": relative_error,
        "contribution_matched_num_trials": int(max(1, num_random_trials)),
        "num_random_trials": int(max(1, num_random_trials)),
    }
    return mask, diagnostics
