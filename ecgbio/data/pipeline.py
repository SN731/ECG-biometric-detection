"""End-to-end dataset preprocessing & caching pipeline shared across models."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ecgbio.config import ExperimentConfig
from ecgbio.data.adapters import SessionRecord, get_adapter
from ecgbio.data.datasets import ECGBeatDataset
from ecgbio.data.preprocess import build_multi_beat_context, preprocess_recording
from ecgbio.data.quality import QualityReport, assess_beat_quality
from ecgbio.data.splits import SampleRef

logger = logging.getLogger(__name__)


@dataclass
class ProcessedSessionData:
    """Processed beats & QC stats for a single `(subject_id, session_id)`."""

    subject_id: str
    session_id: str
    beats: np.ndarray  # shape: (N, 1, L)
    r_peaks: np.ndarray
    rr_ms: np.ndarray
    quality_report: QualityReport
    next_r_overlap_count: int
    total_detected_peaks: int
    recording_date: str | None = None


@dataclass
class DatasetPreparationSummary:
    """Global statistics produced during dataset preprocessing & QC."""

    dataset: str
    session_definition: str
    total_recordings: int
    detector_failures: int
    total_beats_before_qc: int
    total_beats_after_qc: int
    overall_rejection_rate: float
    total_next_r_overlaps: int
    per_subject_rejection_rate: dict[str, float] = field(default_factory=dict)


def prepare_dataset(
    cfg: ExperimentConfig,
    max_subjects: int | None = None,
) -> tuple[dict[str, dict[str, ProcessedSessionData]], DatasetPreparationSummary]:
    """Load raw recordings, run identical preprocessing + QC, and group by subject/session."""
    adapter = get_adapter(cfg.data.dataset)
    records: list[SessionRecord] = adapter.discover_records(
        raw_dir=cfg.data.raw_dir,
        session_definition=cfg.data.session_definition,
        lead_index=cfg.data.lead_index,
    )
    if max_subjects is not None:
        kept_subs = sorted({r.subject_id for r in records})[:max_subjects]
        kept_set = set(kept_subs)
        records = [r for r in records if r.subject_id in kept_set]

    grouped: dict[str, dict[str, ProcessedSessionData]] = {}
    detector_failures = 0
    total_before_qc = 0
    total_after_qc = 0
    total_overlaps = 0
    sub_before: dict[str, int] = {}
    sub_rejected: dict[str, int] = {}

    for rec in records:
        try:
            raw_sig, orig_fs = adapter.load_signal(rec)
        except Exception as exc:
            logger.warning("Skipping %s due to read error: %s", rec.record_path, exc)
            detector_failures += 1
            continue

        _, ext = preprocess_recording(
            raw_sig, orig_fs=orig_fs, data_cfg=cfg.data, prep_cfg=cfg.preprocessing
        )
        if ext.detector_failed or len(ext.beats) == 0:
            detector_failures += 1
            continue

        keep_mask, q_report = assess_beat_quality(
            ext.beats, rr_ms=ext.rr_ms, qc_cfg=cfg.quality_control
        )
        kept_beats = ext.beats[keep_mask]
        kept_peaks = ext.r_peaks[keep_mask]
        kept_rr = ext.rr_ms[keep_mask]

        if cfg.data.multi_beat_context > 1:
            kept_beats, end_idx = build_multi_beat_context(
                kept_beats, context_n=cfg.data.multi_beat_context
            )
            if len(end_idx) > 0:
                kept_peaks = kept_peaks[end_idx]
                kept_rr = kept_rr[end_idx]
            else:
                kept_peaks = np.empty(0, dtype=np.int64)
                kept_rr = np.empty(0, dtype=np.float64)

        total_before_qc += q_report.total_beats
        total_after_qc += len(kept_beats)
        total_overlaps += ext.next_r_overlap_count
        sub_before[rec.subject_id] = sub_before.get(rec.subject_id, 0) + q_report.total_beats
        sub_rejected[rec.subject_id] = sub_rejected.get(rec.subject_id, 0) + q_report.rejected_beats

        if len(kept_beats) < cfg.data.min_beats_per_session:
            continue

        session_dict = grouped.setdefault(rec.subject_id, {})
        if rec.session_id in session_dict:
            prev = session_dict[rec.session_id]
            merged_beats = np.concatenate([prev.beats, kept_beats], axis=0)
            merged_peaks = np.concatenate([prev.r_peaks, kept_peaks], axis=0)
            merged_rr = np.concatenate([prev.rr_ms, kept_rr], axis=0)
            merged_total = prev.quality_report.total_beats + q_report.total_beats
            merged_kept = prev.quality_report.kept_beats + q_report.kept_beats
            merged_rej = merged_total - merged_kept
            session_dict[rec.session_id] = ProcessedSessionData(
                subject_id=rec.subject_id,
                session_id=rec.session_id,
                beats=merged_beats,
                r_peaks=merged_peaks,
                rr_ms=merged_rr,
                quality_report=QualityReport(
                    total_beats=merged_total,
                    kept_beats=merged_kept,
                    rejected_beats=merged_rej,
                    rejection_rate=float(merged_rej / max(1, merged_total)),
                    reasons={},
                ),
                next_r_overlap_count=prev.next_r_overlap_count + ext.next_r_overlap_count,
                total_detected_peaks=prev.total_detected_peaks + ext.total_detected_peaks,
                recording_date=prev.recording_date or rec.recording_date,
            )
        else:
            session_dict[rec.session_id] = ProcessedSessionData(
                subject_id=rec.subject_id,
                session_id=rec.session_id,
                beats=kept_beats,
                r_peaks=kept_peaks,
                rr_ms=kept_rr,
                quality_report=q_report,
                next_r_overlap_count=ext.next_r_overlap_count,
                total_detected_peaks=ext.total_detected_peaks,
                recording_date=rec.recording_date,
            )

    per_sub_rej_rate = {
        sub: float(sub_rejected[sub] / max(1, sub_before[sub])) for sub in sorted(sub_before)
    }
    overall_rej = float((total_before_qc - total_after_qc) / max(1, total_before_qc))
    summary = DatasetPreparationSummary(
        dataset=cfg.data.dataset,
        session_definition=cfg.data.session_definition,
        total_recordings=len(records),
        detector_failures=detector_failures,
        total_beats_before_qc=total_before_qc,
        total_beats_after_qc=total_after_qc,
        overall_rejection_rate=overall_rej,
        total_next_r_overlaps=total_overlaps,
        per_subject_rejection_rate=per_sub_rej_rate,
    )
    return grouped, summary


def build_beat_counts(
    grouped: dict[str, dict[str, ProcessedSessionData]],
) -> dict[str, dict[str, int]]:
    """Extract `{subject_id: {session_id: n_beats}}` for split generators."""
    return {
        sub_id: {sess_id: len(sess.beats) for sess_id, sess in sessions.items()}
        for sub_id, sessions in grouped.items()
    }


def materialize_dataset(
    grouped: dict[str, dict[str, ProcessedSessionData]],
    refs: list[SampleRef],
    transform: Any = None,
) -> ECGBeatDataset:
    """Gather beats and labels for a `SplitBundle` split list."""
    if not refs:
        return ECGBeatDataset(
            beats=np.empty((0, 1, 1), dtype=np.float32),
            labels=np.empty((0,), dtype=np.int64),
            transform=transform,
        )
    beats_list = [grouped[r.subject_id][r.session_id].beats[r.beat_pos] for r in refs]
    labels_arr = np.asarray([r.label for r in refs], dtype=np.int64)
    return ECGBeatDataset(
        beats=np.stack(beats_list, axis=0), labels=labels_arr, transform=transform
    )
