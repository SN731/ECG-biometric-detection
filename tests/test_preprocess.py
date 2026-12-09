"""Unit tests for ECG preprocessing on synthetic waveforms."""

from __future__ import annotations

import numpy as np

from src.preprocess import detect_r_peaks, preprocess_recording, segment_and_filter_beats


def _make_synthetic_ecg(
    duration_sec: float = 10.0, fs: float = 500.0, bpm: float = 72.0
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a clean multi-beat P-QRS-T ECG signal with known R-peak locations."""
    t = np.arange(0, int(duration_sec * fs)) / fs
    rr = 60.0 / bpm
    r_times = np.arange(0.6, duration_sec - 0.6, rr)
    sig = np.zeros_like(t, dtype=np.float32)

    for rt in r_times:
        # P wave, Q dip, sharp R peak, S dip, T wave
        sig += 0.15 * np.exp(-(((t - (rt - 0.16)) / 0.025) ** 2))
        sig -= 0.12 * np.exp(-(((t - (rt - 0.03)) / 0.010) ** 2))
        sig += 1.40 * np.exp(-(((t - rt) / 0.012) ** 2))
        sig -= 0.25 * np.exp(-(((t - (rt + 0.03)) / 0.012) ** 2))
        sig += 0.30 * np.exp(-(((t - (rt + 0.24)) / 0.045) ** 2))

    # Add realistic baseline wander (0.25 Hz) + mild Gaussian noise
    sig += 0.25 * np.sin(2.0 * np.pi * 0.25 * t).astype(np.float32)
    rng = np.random.default_rng(42)
    sig += rng.normal(0.0, 0.02, size=sig.shape).astype(np.float32)
    return sig.astype(np.float32), np.round(r_times * fs).astype(np.int64)


def test_preprocess_synthetic_ecg_detects_peaks_and_normalizes() -> None:
    raw, true_peaks_500 = _make_synthetic_ecg(duration_sec=12.0, fs=500.0, bpm=72.0)
    filtered, peaks_250, beats, qc = preprocess_recording(
        raw,
        orig_fs=500.0,
        target_fs=250.0,
        beat_before_ms=280.0,
        beat_after_ms=440.0,
    )
    assert filtered.dtype == np.float32
    assert beats.dtype == np.float32
    assert beats.ndim == 2
    assert beats.shape[1] == 180  # (280 + 440) ms * 250 Hz = 180 samples
    assert qc["kept_beats"] >= 10

    # Detected R-peaks should align within 15 ms (4 samples @ 250 Hz) of true synthetic peaks
    true_peaks_250 = true_peaks_500 // 2
    matched = sum(1 for tp in true_peaks_250[1:-1] if np.min(np.abs(peaks_250 - tp)) <= 4)
    assert matched >= len(true_peaks_250[1:-1]) - 1

    # Verify per-beat z-score normalization
    assert np.allclose(np.mean(beats, axis=1), 0.0, atol=1e-4)
    assert np.allclose(np.std(beats, axis=1), 1.0, atol=1e-3)


def test_bad_beat_rejection_removes_spike_and_flatline() -> None:
    raw, _ = _make_synthetic_ecg(duration_sec=10.0, fs=250.0, bpm=70.0)
    peaks = detect_r_peaks(raw, fs=250.0)
    assert peaks.size >= 8

    # Corrupt beat index 2 with a huge motion spike and beat index 4 with flatline
    corrupted = raw.copy()
    p2 = peaks[2]
    corrupted[p2 - 20 : p2 + 20] = 50.0
    p4 = peaks[4]
    corrupted[p4 - 70 : p4 + 110] = 0.0

    beats, valid_peaks, qc = segment_and_filter_beats(
        corrupted,
        r_peaks=peaks,
        fs=250.0,
        before_ms=280.0,
        after_ms=440.0,
        min_corr=0.70,
    )
    assert qc["rejected_flat_or_spike"] + qc["rejected_corr"] >= 2
    assert p4 not in valid_peaks
    assert beats.shape[0] < peaks.size
