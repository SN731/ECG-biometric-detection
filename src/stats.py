"""Statistical inference helpers: subject-level cluster bootstrap CIs, paired tests, Holm correction."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def holm_bonferroni(p_values: Sequence[float | None]) -> List[float | None]:
    """Apply Holm-Bonferroni step-down family-wise error correction.

    Preserves `None` entries and adjusts only valid finite p-values.
    """
    valid_indices = [i for i, p in enumerate(p_values) if p is not None and np.isfinite(float(p))]
    out: List[float | None] = [None] * len(p_values)
    m = len(valid_indices)
    if m == 0:
        return out

    sorted_idx = sorted(valid_indices, key=lambda idx: float(p_values[idx]))  # type: ignore[arg-type]
    running_max = 0.0
    for rank, orig_idx in enumerate(sorted_idx):
        raw_p = float(p_values[orig_idx])  # type: ignore[arg-type]
        adj = min(1.0, (m - rank) * raw_p)
        running_max = max(running_max, adj)
        out[orig_idx] = float(running_max)
    return out


def subject_cluster_bootstrap_ci(
    subject_values: Sequence[float] | Dict[str, float],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute subject-level cluster bootstrap confidence interval (resampling subjects)."""
    if isinstance(subject_values, dict):
        vals = np.asarray(list(subject_values.values()), dtype=np.float64)
    else:
        vals = np.asarray(list(subject_values), dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    n_sub = int(vals.size)
    if n_sub == 0:
        return {"n_subjects": 0, "mean": None, "ci_low": None, "ci_high": None}

    mean = float(np.mean(vals))
    if n_sub == 1:
        return {"n_subjects": 1, "mean": mean, "ci_low": mean, "ci_high": mean}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_sub, size=(int(n_boot), n_sub))
    boot_means = np.mean(vals[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    return {"n_subjects": n_sub, "mean": mean, "ci_low": ci_low, "ci_high": ci_high}


def weighted_subject_cluster_bootstrap_ci(
    subject_correct_total: Dict[str, Tuple[int, int]],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Subject-level cluster bootstrap CI for micro-averaged accuracy (resampling subjects)."""
    if not subject_correct_total:
        return {"n_subjects": 0, "mean": None, "ci_low": None, "ci_high": None}
    subs = sorted(subject_correct_total.keys())
    correct_arr = np.asarray([subject_correct_total[s][0] for s in subs], dtype=np.float64)
    total_arr = np.asarray([subject_correct_total[s][1] for s in subs], dtype=np.float64)
    n_sub = len(subs)
    denom_all = float(np.sum(total_arr))
    if denom_all <= 0:
        return {"n_subjects": n_sub, "mean": None, "ci_low": None, "ci_high": None}
    mean = float(100.0 * np.sum(correct_arr) / denom_all)
    if n_sub == 1:
        return {"n_subjects": 1, "mean": mean, "ci_low": mean, "ci_high": mean}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_sub, size=(int(n_boot), n_sub))
    boot_num = np.sum(correct_arr[idx], axis=1)
    boot_den = np.maximum(1.0, np.sum(total_arr[idx], axis=1))
    boot_means = 100.0 * (boot_num / boot_den)
    alpha = (1.0 - ci) / 2.0
    return {
        "n_subjects": n_sub,
        "mean": mean,
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha)),
    }


def paired_subject_bootstrap_diff(
    sub_a: Dict[str, float],
    sub_b: Dict[str, float],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cluster-bootstrap the paired difference (A - B) over shared subjects."""
    common = sorted(set(sub_a.keys()) & set(sub_b.keys()))
    if not common:
        return {"n_subjects": 0, "diff_mean": None, "ci_low": None, "ci_high": None, "p_boot": None}
    diffs = np.asarray([float(sub_a[s]) - float(sub_b[s]) for s in common], dtype=np.float64)
    res = subject_cluster_bootstrap_ci(diffs, n_boot=n_boot, ci=ci, seed=seed)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(int(n_boot), len(diffs)))
    boot_means = np.mean(diffs[idx], axis=1)
    # Two-sided bootstrap p-value centered at 0
    p_left = float(np.mean(boot_means <= 0.0))
    p_right = float(np.mean(boot_means >= 0.0))
    p_boot = float(min(1.0, 2.0 * min(p_left, p_right)))
    return {
        "n_subjects": len(common),
        "diff_mean": res["mean"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
        "p_boot": p_boot,
    }


def paired_seed_test(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, float | None]:
    """Paired t-test and Wilcoxon signed-rank test across matching random seeds."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.size < 2 or a.size != b.size:
        return {"t_p": None, "wilcoxon_p": None}
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"t_p": 1.0, "wilcoxon_p": 1.0}
    _, t_p = stats.ttest_rel(a, b)
    try:
        _, w_p = stats.wilcoxon(a, b)
        w_out: float | None = float(w_p)
    except ValueError:
        w_out = None
    return {"t_p": float(t_p), "wilcoxon_p": w_out}


def decompose_partition_seed_variance(
    matrix_by_partition_seed: Dict[int, List[float]],
) -> Dict[str, Any]:
    """Separate partition variance from seed variance across K fixed folds x S seeds."""
    part_means = []
    within_vars = []
    all_vals = []
    for k in sorted(matrix_by_partition_seed.keys()):
        vals = [float(v) for v in matrix_by_partition_seed[k] if v is not None and np.isfinite(v)]
        if not vals:
            continue
        part_means.append(float(np.mean(vals)))
        all_vals.extend(vals)
        if len(vals) > 1:
            within_vars.append(float(np.var(vals, ddof=1)))

    if not all_vals:
        return {"n_partitions": 0, "n_runs": 0, "grand_mean": None, "partition_sd": None, "seed_sd": None}

    grand_mean = float(np.mean(all_vals))
    partition_sd = float(np.std(part_means, ddof=1)) if len(part_means) > 1 else 0.0
    seed_sd = float(np.sqrt(np.mean(within_vars))) if within_vars else 0.0
    return {
        "n_partitions": len(part_means),
        "n_runs": len(all_vals),
        "grand_mean": grand_mean,
        "partition_sd": partition_sd,
        "seed_sd": seed_sd,
    }
