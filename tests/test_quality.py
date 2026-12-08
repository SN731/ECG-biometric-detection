"""Unit tests for beat-level quality control (QC)."""

from __future__ import annotations

import neurokit2 as nk
import numpy as np

from ecgbio.config import DataConfig, PreprocessingConfig, QualityControlConfig
from ecgbio.data.preprocess import preprocess_recording
from ecgbio.data.quality import assess_beat_quality


def test_qc_rejects_corrupted_beats_and_keeps_clean_ones() -> None:
    ecg = nk.ecg_simulate(duration=12, sampling_rate=250, heart_rate=70, random_state=123)
    _, ext = preprocess_recording(
        ecg, orig_fs=250, data_cfg=DataConfig(target_fs=250), prep_cfg=PreprocessingConfig()
    )
    beats = ext.beats.copy()
    rr_ms = ext.rr_ms.copy()
    assert len(beats) >= 8

    # Inject 3 controlled failure modes
    beats[0, 0, :] = 0.0  # flatline
    beats[1, 0, :] = 15.0 * np.sin(np.linspace(0, 6 * np.pi, beats.shape[-1]))  # amplitude outlier
    beats[2, 0, :] = -beats[2, 0, :]  # inverted / low template correlation

    keep, report = assess_beat_quality(beats, rr_ms=rr_ms, qc_cfg=QualityControlConfig())
    assert not keep[0]
    assert not keep[1]
    assert not keep[2]
    assert report.rejected_beats >= 3
    assert report.kept_beats >= 5
    assert report.reasons["flatline"] >= 1
    assert report.reasons["amplitude"] >= 1
    assert report.reasons["template_corr"] >= 1


def test_qc_rejects_rr_outliers() -> None:
    beat = np.sin(np.linspace(0, 2 * np.pi, 300)).astype(np.float32)
    beats = np.stack([beat] * 4, axis=0)[:, None, :]
    rr_ms = np.array([np.nan, 850.0, 200.0, 2500.0])  # 200ms & 2500ms outside [300, 2000]
    keep, report = assess_beat_quality(beats, rr_ms=rr_ms, qc_cfg=QualityControlConfig())
    assert keep[0] and keep[1]
    assert not keep[2] and not keep[3]
    assert report.reasons["rr_outlier"] == 2
