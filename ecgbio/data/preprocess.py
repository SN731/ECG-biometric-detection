"""Pure, deterministic ECG signal preprocessing and beat segmentation pipeline."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal

import neurokit2 as nk
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from wfdb.processing import xqrs_detect

from ecgbio.config import DataConfig, PreprocessingConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BeatExtractionResult:
    """Outputs and diagnostic counters from beat segmentation."""

    beats: np.ndarray  # shape: (N, 1, L)
    r_peaks: np.ndarray  # indices in resampled signal for kept windows
    rr_ms: np.ndarray  # RR interval preceding each beat (NaN for first beat)
    next_r_overlap_count: int
    total_detected_peaks: int
    detector_failed: bool


def resample_signal(signal: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
    """Resample 1D ECG signal from `orig_fs` to `target_fs` using polyphase filtering."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D signal, got shape {arr.shape}")
    if orig_fs <= 0 or target_fs <= 0:
        raise ValueError("Sampling frequencies must be positive")
    if orig_fs == target_fs or len(arr) == 0:
        return arr.copy()
    divisor = math.gcd(int(orig_fs), int(target_fs))
    up = int(target_fs) // divisor
    down = int(orig_fs) // divisor
    return np.asarray(resample_poly(arr, up=up, down=down), dtype=np.float64)


def bandpass_filter(
    signal: np.ndarray,
    fs: int,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter using SOS `sosfiltfilt`."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D signal, got shape {arr.shape}")
    nyq = 0.5 * fs
    if high_hz >= nyq:
        raise ValueError(f"high_hz ({high_hz}) must be strictly less than Nyquist ({nyq})")
    if low_hz <= 0.0 or low_hz >= high_hz:
        raise ValueError(f"Invalid bandpass cutoffs: low={low_hz}, high={high_hz}")
    sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    return np.asarray(sosfiltfilt(sos, arr), dtype=np.float64)


def normalize_signal(
    signal: np.ndarray,
    method: Literal["zscore", "robust", "none"] = "zscore",
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply per-recording amplitude normalization."""
    arr = np.asarray(signal, dtype=np.float64)
    if method == "none":
        return arr.copy()
    if method == "zscore":
        std = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (std + eps)
    if method == "robust":
        med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        iqr = float(q75 - q25)
        scale = iqr if iqr > eps else float(np.std(arr))
        return (arr - med) / (scale + eps)
    raise ValueError(f"Unsupported normalization method: {method}")


def detect_r_peaks(
    signal: np.ndarray,
    fs: int,
    detector: Literal["xqrs", "neurokit2", "pantompkins"] = "xqrs",
) -> tuple[np.ndarray, bool]:
    """Detect R-peak sample indices. Returns `(r_peaks, failed_flag)`."""
    arr = np.asarray(signal, dtype=np.float64)
    if len(arr) < fs:
        logger.warning("Signal too short (%d samples) for R-peak detection at fs=%d", len(arr), fs)
        return np.empty(0, dtype=np.int64), True

    try:
        if detector == "xqrs":
            peaks = xqrs_detect(sig=arr, fs=fs, verbose=False)
            r_peaks = np.asarray(peaks, dtype=np.int64)
        elif detector == "neurokit2":
            _, info = nk.ecg_peaks(arr, sampling_rate=fs, method="neurokit")
            r_peaks = np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
        elif detector == "pantompkins":
            _, info = nk.ecg_peaks(arr, sampling_rate=fs, method="pantompkins1985")
            r_peaks = np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
        else:
            raise ValueError(f"Unsupported R-peak detector: {detector}")
    except Exception as exc:
        logger.warning("R-peak detector '%s' failed: %s", detector, exc)
        return np.empty(0, dtype=np.int64), True

    r_peaks = np.unique(r_peaks[(r_peaks >= 0) & (r_peaks < len(arr))])
    if len(r_peaks) == 0:
        logger.warning("R-peak detector '%s' returned 0 peaks.", detector)
        return r_peaks, True
    return r_peaks, False


def extract_beats(
    signal: np.ndarray,
    r_peaks: np.ndarray,
    fs: int,
    before_ms: float = 400.0,
    after_ms: float = 800.0,
) -> BeatExtractionResult:
    """Slice beat windows `[R - before, R + after)` and count next-R-peak overlaps."""
    arr = np.asarray(signal, dtype=np.float32)
    before_samp = round(before_ms * fs / 1000.0)
    after_samp = round(after_ms * fs / 1000.0)
    beat_len = before_samp + after_samp

    peaks = np.sort(np.asarray(r_peaks, dtype=np.int64))
    beats_list: list[np.ndarray] = []
    kept_peaks: list[int] = []
    rr_list: list[float] = []
    next_r_overlap_count = 0

    for idx, r in enumerate(peaks):
        start = int(r) - before_samp
        end = int(r) + after_samp
        if start < 0 or end > len(arr):
            continue
        if idx + 1 < len(peaks) and int(peaks[idx + 1]) < end:
            next_r_overlap_count += 1
        rr_val = float(r - peaks[idx - 1]) * 1000.0 / fs if idx > 0 else float("nan")
        beats_list.append(arr[start:end])
        kept_peaks.append(int(r))
        rr_list.append(rr_val)

    if not beats_list:
        empty = np.empty((0, 1, beat_len), dtype=np.float32)
        return BeatExtractionResult(
            beats=empty,
            r_peaks=np.empty(0, dtype=np.int64),
            rr_ms=np.empty(0, dtype=np.float64),
            next_r_overlap_count=0,
            total_detected_peaks=len(peaks),
            detector_failed=len(peaks) == 0,
        )

    beats_arr = np.expand_dims(np.stack(beats_list, axis=0), axis=1).astype(np.float32)
    return BeatExtractionResult(
        beats=beats_arr,
        r_peaks=np.asarray(kept_peaks, dtype=np.int64),
        rr_ms=np.asarray(rr_list, dtype=np.float64),
        next_r_overlap_count=next_r_overlap_count,
        total_detected_peaks=len(peaks),
        detector_failed=False,
    )


def build_multi_beat_context(beats: np.ndarray, context_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate `context_n` consecutive beats into `(M, 1, context_n * L)` windows.

    Returns `(windows, end_indices)` where `end_indices` gives the index of the last
    beat in each window (used for temporal split / purge-gap checks).
    """
    if context_n < 1:
        raise ValueError("context_n must be >= 1")
    if len(beats) < context_n:
        beat_len = beats.shape[-1] if beats.ndim == 3 else 0
        return np.empty((0, 1, context_n * beat_len), dtype=np.float32), np.empty(0, dtype=np.int64)
    if context_n == 1:
        return beats.astype(np.float32), np.arange(len(beats), dtype=np.int64)

    windows = []
    end_indices = []
    for end_idx in range(context_n - 1, len(beats)):
        chunk = beats[end_idx - context_n + 1 : end_idx + 1, 0, :]
        windows.append(chunk.reshape(1, -1))
        end_indices.append(end_idx)
    return np.stack(windows, axis=0).astype(np.float32), np.asarray(end_indices, dtype=np.int64)


def preprocess_recording(
    signal: np.ndarray,
    orig_fs: int,
    data_cfg: DataConfig,
    prep_cfg: PreprocessingConfig,
) -> tuple[np.ndarray, BeatExtractionResult]:
    """Run full shared preprocessing on a single raw 1D ECG recording.

    Returns `(processed_signal, BeatExtractionResult)`.
    """
    resampled = resample_signal(signal, orig_fs=orig_fs, target_fs=data_cfg.target_fs)
    filtered = (
        bandpass_filter(
            resampled,
            fs=data_cfg.target_fs,
            low_hz=prep_cfg.bandpass_low_hz,
            high_hz=prep_cfg.bandpass_high_hz,
            order=prep_cfg.bandpass_order,
        )
        if prep_cfg.bandpass_enabled
        else resampled
    )
    normalized = normalize_signal(filtered, method=prep_cfg.norm_method)
    r_peaks, failed = detect_r_peaks(
        normalized, fs=data_cfg.target_fs, detector=prep_cfg.r_peak_detector
    )
    if failed:
        beat_len = prep_cfg.beat_length_samples(data_cfg.target_fs)
        return normalized, BeatExtractionResult(
            beats=np.empty((0, 1, beat_len), dtype=np.float32),
            r_peaks=np.empty(0, dtype=np.int64),
            rr_ms=np.empty(0, dtype=np.float64),
            next_r_overlap_count=0,
            total_detected_peaks=0,
            detector_failed=True,
        )

    result = extract_beats(
        normalized,
        r_peaks=r_peaks,
        fs=data_cfg.target_fs,
        before_ms=prep_cfg.window_before_ms,
        after_ms=prep_cfg.window_after_ms,
    )
    if prep_cfg.log_next_r_peak_overlap and result.next_r_overlap_count > 0:
        logger.debug(
            "Next-R-peak overlap in %d/%d extracted beats (window_after_ms=%.1f)",
            result.next_r_overlap_count,
            len(result.beats),
            prep_cfg.window_after_ms,
        )
    return normalized, result
