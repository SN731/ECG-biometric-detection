"""ECG signal preprocessing, Pan-Tompkins-style R-peak detection, beat segmentation, and QC.

All operations return float32 NumPy arrays to minimize RAM usage on CPU-only laptops.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, iirnotch, resample_poly, sosfiltfilt


def resample_signal(signal: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    """Resample a 1D ECG signal to `target_fs` using polyphase filtering."""
    sig = np.asarray(signal, dtype=np.float32).ravel()
    if orig_fs <= 0 or target_fs <= 0:
        raise ValueError(f"Sampling rates must be positive; got orig={orig_fs}, target={target_fs}.")
    if abs(orig_fs - target_fs) < 1e-6:
        return sig

    ratio = Fraction(float(target_fs) / float(orig_fs)).limit_denominator(1000)
    resampled = resample_poly(sig, up=ratio.numerator, down=ratio.denominator)
    return resampled.astype(np.float32)


def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter to remove baseline wander and high-freq noise."""
    sig = np.asarray(signal, dtype=np.float32).ravel()
    nyq = 0.5 * fs
    low = max(1e-4, lowcut / nyq)
    high = min(0.99, highcut / nyq)
    if low >= high:
        raise ValueError(f"Invalid bandpass bounds ({lowcut}, {highcut}) for fs={fs} Hz.")
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    # Ensure signal is long enough for sosfiltfilt default padlen.
    if sig.size <= 3 * (2 * order + 1):
        return sig.copy()
    filtered = sosfiltfilt(sos, sig)
    return filtered.astype(np.float32)


def notch_filter(
    signal: np.ndarray,
    fs: float,
    notch_freq: Optional[float] = None,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Optional zero-phase IIR notch filter (e.g., 50 Hz in India/EU or 60 Hz in US)."""
    sig = np.asarray(signal, dtype=np.float32).ravel()
    if notch_freq is None or notch_freq <= 0 or notch_freq >= 0.5 * fs:
        return sig
    b, a = iirnotch(w0=notch_freq, Q=quality_factor, fs=fs)
    if sig.size <= 15:
        return sig.copy()
    return filtfilt(b, a, sig).astype(np.float32)


def detect_r_peaks(
    signal: np.ndarray,
    fs: float,
    min_rr_ms: float = 300.0,
    refine_window_ms: float = 60.0,
) -> np.ndarray:
    """Detect R-peaks using a documented Pan-Tompkins-style pipeline:
    1) 5-15 Hz QRS bandpass isolation
    2) First-order derivative (slope emphasis)
    3) Squaring (nonlinear energy amplification)
    4) 150 ms moving-window integration (MWA)
    5) Adaptive thresholding + refractory distance (min_rr_ms)
    6) Local peak refinement on the filtered ECG signal within +-refine_window_ms
    """
    sig = np.asarray(signal, dtype=np.float32).ravel()
    if sig.size < int(0.6 * fs):
        return np.array([], dtype=np.int64)

    # 1. QRS-focused bandpass (5-15 Hz)
    qrs = bandpass_filter(sig, fs=fs, lowcut=5.0, highcut=min(15.0, 0.45 * fs), order=2)

    # 2. Derivative & 3. Squaring
    diff = np.diff(qrs, prepend=qrs[0])
    squared = diff ** 2

    # 4. Moving-window integration (~150 ms)
    win_len = max(1, int(round(0.150 * fs)))
    kernel = np.ones(win_len, dtype=np.float32) / float(win_len)
    mwi = np.convolve(squared, kernel, mode="same")

    # 5. Adaptive peak finding on MWI envelope
    min_dist = max(1, int(round((min_rr_ms / 1000.0) * fs)))
    robust_scale = float(np.percentile(mwi, 95))
    baseline_noise = float(np.median(mwi))
    height_thresh = max(baseline_noise + 0.15 * (robust_scale - baseline_noise), 1e-8)

    rough_peaks, _ = find_peaks(mwi, distance=min_dist, height=height_thresh)
    if rough_peaks.size == 0:
        return np.array([], dtype=np.int64)

    # 6. Refine each peak to true local R apex in the filtered signal
    half_win = max(1, int(round((refine_window_ms / 1000.0) * fs)))
    refined: list[int] = []
    # Determine dominant QRS polarity globally so inverted leads still align cleanly
    polarity = 1.0
    rough_vals = sig[rough_peaks]
    if np.median(rough_vals) < -abs(np.median(sig)) - 0.1 * np.std(sig):
        polarity = -1.0

    for idx in rough_peaks:
        start = max(0, int(idx) - half_win)
        end = min(sig.size, int(idx) + half_win + 1)
        seg = polarity * sig[start:end]
        local_idx = start + int(np.argmax(seg))
        if not refined or (local_idx - refined[-1]) >= min_dist:
            refined.append(local_idx)
        else:
            # Keep the stronger peak if two fall inside refractory period
            if (polarity * sig[local_idx]) > (polarity * sig[refined[-1]]):
                refined[-1] = local_idx

    return np.asarray(refined, dtype=np.int64)


def segment_and_filter_beats(
    signal: np.ndarray,
    r_peaks: np.ndarray,
    fs: float,
    before_ms: float = 280.0,
    after_ms: float = 440.0,
    min_rr_ms: float = 300.0,
    max_rr_ms: float = 2000.0,
    min_corr: float = 0.70,
    normalize_per_beat: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Slice fixed windows around R-peaks, reject corrupted/outlier beats, and normalize.

    Returns:
        beats: float32 array of shape (N_valid, L)
        valid_peaks: int64 array of R-peak sample indices kept
        qc_stats: counts of detected, kept, and rejected beats by reason
    """
    sig = np.asarray(signal, dtype=np.float32).ravel()
    peaks = np.asarray(r_peaks, dtype=np.int64).ravel()

    n_before = int(round((before_ms / 1000.0) * fs))
    n_after = int(round((after_ms / 1000.0) * fs))
    beat_len = n_before + n_after

    qc_stats = {
        "detected_peaks": int(peaks.size),
        "rejected_boundary": 0,
        "rejected_rr": 0,
        "rejected_flat_or_spike": 0,
        "rejected_corr": 0,
        "kept_beats": 0,
    }

    if peaks.size == 0 or sig.size < beat_len:
        return np.empty((0, beat_len), dtype=np.float32), np.empty((0,), dtype=np.int64), qc_stats

    min_rr_samp = (min_rr_ms / 1000.0) * fs
    max_rr_samp = (max_rr_ms / 1000.0) * fs

    candidates = []
    candidate_peaks = []
    for i, pk in enumerate(peaks):
        start = int(pk) - n_before
        end = int(pk) + n_after
        if start < 0 or end > sig.size:
            qc_stats["rejected_boundary"] += 1
            continue

        # Check RR interval against neighbor peak when multiple peaks exist
        rr_ok = True
        if peaks.size >= 2:
            if i > 0:
                rr_prev = peaks[i] - peaks[i - 1]
                if rr_prev < min_rr_samp or rr_prev > max_rr_samp:
                    rr_ok = False
            if i < peaks.size - 1 and not rr_ok:
                rr_next = peaks[i + 1] - peaks[i]
                if min_rr_samp <= rr_next <= max_rr_samp:
                    rr_ok = True
        if not rr_ok:
            qc_stats["rejected_rr"] += 1
            continue

        beat = sig[start:end].astype(np.float32)
        std = float(np.std(beat))
        if std < 1e-6 or not np.all(np.isfinite(beat)):
            qc_stats["rejected_flat_or_spike"] += 1
            continue

        z_beat = (beat - float(np.mean(beat))) / (std + 1e-6)
        if float(np.max(np.abs(z_beat))) > 12.0:
            qc_stats["rejected_flat_or_spike"] += 1
            continue

        candidates.append(z_beat if normalize_per_beat else beat)
        candidate_peaks.append(int(pk))

    if not candidates:
        return np.empty((0, beat_len), dtype=np.float32), np.empty((0,), dtype=np.int64), qc_stats

    beats_arr = np.stack(candidates, axis=0).astype(np.float32)
    peaks_arr = np.asarray(candidate_peaks, dtype=np.int64)

    # Morphological consistency check against recording median beat (when >= 3 beats exist)
    if beats_arr.shape[0] >= 3 and min_corr > 0.0:
        template = np.median(beats_arr, axis=0)
        template_centered = template - np.mean(template)
        t_norm = float(np.linalg.norm(template_centered)) + 1e-8

        keep_mask = np.ones(beats_arr.shape[0], dtype=bool)
        for idx in range(beats_arr.shape[0]):
            b_c = beats_arr[idx] - np.mean(beats_arr[idx])
            b_norm = float(np.linalg.norm(b_c)) + 1e-8
            corr = float(np.dot(b_c, template_centered) / (b_norm * t_norm))
            if corr < min_corr:
                keep_mask[idx] = False
                qc_stats["rejected_corr"] += 1

        beats_arr = beats_arr[keep_mask]
        peaks_arr = peaks_arr[keep_mask]

    qc_stats["kept_beats"] = int(beats_arr.shape[0])
    return beats_arr.astype(np.float32), peaks_arr, qc_stats


def preprocess_recording(
    raw_signal: np.ndarray,
    orig_fs: float,
    target_fs: float = 250.0,
    bandpass_low: float = 0.5,
    bandpass_high: float = 40.0,
    notch_freq: Optional[float] = None,
    beat_before_ms: float = 280.0,
    beat_after_ms: float = 440.0,
    min_corr: float = 0.70,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Run full preprocessing pipeline on one raw 1D ECG recording."""
    resampled = resample_signal(raw_signal, orig_fs=orig_fs, target_fs=target_fs)
    filtered = bandpass_filter(resampled, fs=target_fs, lowcut=bandpass_low, highcut=bandpass_high)
    if notch_freq is not None:
        filtered = notch_filter(filtered, fs=target_fs, notch_freq=notch_freq)

    r_peaks = detect_r_peaks(filtered, fs=target_fs)
    beats, valid_peaks, qc_stats = segment_and_filter_beats(
        filtered,
        r_peaks=r_peaks,
        fs=target_fs,
        before_ms=beat_before_ms,
        after_ms=beat_after_ms,
        min_corr=min_corr,
    )
    return filtered, valid_peaks, beats, qc_stats
