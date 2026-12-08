"""Unit tests for ECG signal preprocessing, beat segmentation, and multi-beat context."""

from __future__ import annotations

import neurokit2 as nk
import numpy as np

from ecgbio.config import DataConfig, PreprocessingConfig
from ecgbio.data.augment import ECGAugmentor
from ecgbio.data.preprocess import (
    bandpass_filter,
    build_multi_beat_context,
    detect_r_peaks,
    extract_beats,
    normalize_signal,
    preprocess_recording,
    resample_signal,
)
from ecgbio.data.samplers import PKBatchSampler


def test_resample_and_bandpass_filter() -> None:
    fs_orig = 500
    duration_s = 6.0
    t = np.arange(int(fs_orig * duration_s)) / fs_orig
    # 0.08 Hz baseline drift + 12 Hz QRS-like component + 90 Hz noise
    sig = (
        2.0 * np.sin(2 * np.pi * 0.08 * t)
        + np.sin(2 * np.pi * 12.0 * t)
        + 1.5 * np.sin(2 * np.pi * 90.0 * t)
    )

    res = resample_signal(sig, orig_fs=500, target_fs=250)
    assert len(res) == 1500

    filt = bandpass_filter(res, fs=250, low_hz=0.5, high_hz=40.0, order=4)
    assert len(filt) == len(res)
    # 12 Hz passes with ~unit amplitude (std ~ 0.707), while 0.08 Hz and 90 Hz are attenuated
    assert 0.5 < np.std(filt) < 0.9


def test_normalize_methods() -> None:
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    z = normalize_signal(arr, method="zscore")
    assert np.isclose(np.mean(z), 0.0, atol=1e-6)
    assert np.isclose(np.std(z), 1.0, atol=1e-5)

    r = normalize_signal(arr, method="robust")
    assert np.isclose(np.median(r), 0.0, atol=1e-6)


def test_r_peak_and_beat_shapes_plus_next_r_overlap() -> None:
    # Fast heart rate (140 bpm -> RR ~ 429 ms < 800 ms window_after_ms)
    ecg = nk.ecg_simulate(duration=10, sampling_rate=500, heart_rate=140, random_state=42)
    data_cfg = DataConfig(target_fs=250)
    prep_cfg = PreprocessingConfig(window_before_ms=400.0, window_after_ms=800.0)

    _, res = preprocess_recording(ecg, orig_fs=500, data_cfg=data_cfg, prep_cfg=prep_cfg)
    assert not res.detector_failed
    assert res.beats.ndim == 3
    assert res.beats.shape[1] == 1
    assert res.beats.shape[2] == 300  # (400 + 800) ms @ 250 Hz
    assert res.next_r_overlap_count > 0

    windows, end_idx = build_multi_beat_context(res.beats, context_n=3)
    assert windows.shape == (len(res.beats) - 2, 1, 900)
    assert end_idx[0] == 2


def test_detect_r_peaks_handles_short_signal_gracefully() -> None:
    peaks, failed = detect_r_peaks(np.zeros(50), fs=250, detector="xqrs")
    assert failed is True
    assert len(peaks) == 0


def test_extract_beats_empty_peaks() -> None:
    res = extract_beats(np.zeros(1000), np.empty(0, dtype=np.int64), fs=250)
    assert res.beats.shape == (0, 1, 300)
    assert res.detector_failed is True


def test_augmentor_and_pk_sampler_determinism() -> None:
    from ecgbio.config import AugmentationConfig

    aug1 = ECGAugmentor(AugmentationConfig(enabled=True), fs=250, seed=7)
    aug2 = ECGAugmentor(AugmentationConfig(enabled=True), fs=250, seed=7)
    x = np.ones((1, 300), dtype=np.float32)
    y1 = aug1(x)
    y2 = aug2(x)
    assert y1.shape == (1, 300)
    assert np.allclose(y1, y2)

    labels = np.repeat(np.arange(6), 5)
    sampler_a = PKBatchSampler(labels, p_classes=3, k_samples=2, seed=42)
    sampler_b = PKBatchSampler(labels, p_classes=3, k_samples=2, seed=42)
    assert list(sampler_a) == list(sampler_b)
    assert len(list(sampler_a)) == 2
