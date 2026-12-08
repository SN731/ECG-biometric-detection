"""Signal quality control for segmented ECG beats."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ecgbio.config import QualityControlConfig


@dataclass(frozen=True)
class QualityReport:
    """Per-recording or per-subject quality filtering summary."""

    total_beats: int
    kept_beats: int
    rejected_beats: int
    rejection_rate: float
    reasons: dict[str, int] = field(default_factory=dict)


def _pearson_corr(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> float:
    x_c = x - np.mean(x)
    y_c = y - np.mean(y)
    denom = float(np.linalg.norm(x_c) * np.linalg.norm(y_c))
    if denom < eps:
        return 0.0
    return float(np.dot(x_c, y_c) / denom)


def assess_beat_quality(
    beats: np.ndarray,
    rr_ms: np.ndarray | None,
    qc_cfg: QualityControlConfig,
) -> tuple[np.ndarray, QualityReport]:
    """Filter low-quality beats using flatline, clipping, amplitude, RR, and template correlation.

    Parameters
    ----------
    beats:
        Array of shape `(N, 1, L)` or `(N, L)`.
    rr_ms:
        Optional array of preceding RR intervals in milliseconds of length `N`.
    qc_cfg:
        Quality control thresholds.
    """
    arr = beats[:, 0, :] if beats.ndim == 3 else beats
    n_beats = len(arr)
    if n_beats == 0:
        return np.empty(0, dtype=bool), QualityReport(
            total_beats=0, kept_beats=0, rejected_beats=0, rejection_rate=0.0, reasons={}
        )

    if not qc_cfg.enabled:
        keep_all = np.ones(n_beats, dtype=bool)
        return keep_all, QualityReport(
            total_beats=n_beats,
            kept_beats=n_beats,
            rejected_beats=0,
            rejection_rate=0.0,
            reasons={},
        )

    reasons: dict[str, int] = {
        "flatline": 0,
        "clipping": 0,
        "amplitude": 0,
        "rr_outlier": 0,
        "template_corr": 0,
    }
    keep = np.ones(n_beats, dtype=bool)

    for i in range(n_beats):
        beat = arr[i]
        if not np.all(np.isfinite(beat)) or float(np.std(beat)) < qc_cfg.flatline_std_min:
            keep[i] = False
            reasons["flatline"] += 1
            continue
        if (
            qc_cfg.clipping_abs_max is not None
            and float(np.max(np.abs(beat))) >= qc_cfg.clipping_abs_max
        ):
            keep[i] = False
            reasons["clipping"] += 1
            continue
        if float(np.max(np.abs(beat))) > qc_cfg.max_abs_zscore:
            keep[i] = False
            reasons["amplitude"] += 1
            continue
        if rr_ms is not None and np.isfinite(rr_ms[i]):
            if rr_ms[i] < qc_cfg.rr_min_ms or rr_ms[i] > qc_cfg.rr_max_ms:
                keep[i] = False
                reasons["rr_outlier"] += 1
                continue

    # Template correlation against per-recording median beat of surviving candidates
    # Evaluated on the core P-QRS-T window (`template_corr_window_frac`) so normal HR
    # variability in the post-T tail does not falsely reject clean beats.
    if np.any(keep):
        lo_frac, hi_frac = qc_cfg.template_corr_window_frac
        n_samples = arr.shape[1]
        lo_idx = max(0, int(round(lo_frac * n_samples)))
        hi_idx = min(n_samples, int(round(hi_frac * n_samples)))
        core_slice = slice(lo_idx, hi_idx) if hi_idx > lo_idx + 4 else slice(None)
        template = np.median(arr[keep, core_slice], axis=0)
        for i in range(n_beats):
            if not keep[i]:
                continue
            corr = _pearson_corr(arr[i, core_slice], template)
            if corr < qc_cfg.min_template_corr:
                keep[i] = False
                reasons["template_corr"] += 1

    kept_count = int(np.sum(keep))
    rejected_count = n_beats - kept_count
    report = QualityReport(
        total_beats=n_beats,
        kept_beats=kept_count,
        rejected_beats=rejected_count,
        rejection_rate=float(rejected_count / n_beats),
        reasons=reasons,
    )
    return keep, report
