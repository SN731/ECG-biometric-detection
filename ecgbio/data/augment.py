"""Training-only ECG augmentations and controlled noise-corruption utilities."""

from __future__ import annotations

import numpy as np

from ecgbio.config import AugmentationConfig


class ECGAugmentor:
    """Apply stochastic training-only perturbations to 1D ECG beat windows."""

    def __init__(self, cfg: AugmentationConfig, fs: int = 250, seed: int = 42) -> None:
        self.cfg = cfg
        self.fs = fs
        self.rng = np.random.default_rng(seed)

    def __call__(self, beat: np.ndarray) -> np.ndarray:
        """Augment a single beat array of shape `(1, L)` or `(L,)`."""
        if not self.cfg.enabled:
            return beat

        out = beat.astype(np.float32, copy=True)
        was_1d = out.ndim == 1
        if was_1d:
            out = out[None, :]

        length = out.shape[-1]

        # 1. Amplitude scaling
        low, high = self.cfg.scale_range
        scale = float(self.rng.uniform(low, high))
        out *= scale

        # 2. Small temporal shift (edge-padded to avoid boundary impulses)
        max_shift = self.cfg.time_shift_max_samples
        if max_shift > 0:
            shift = int(self.rng.integers(-max_shift, max_shift + 1))
            if shift > 0:
                out[:, shift:] = out[:, :-shift]
                out[:, :shift] = out[:, shift : shift + 1]
            elif shift < 0:
                s = -shift
                out[:, :-s] = out[:, s:]
                out[:, -s:] = out[:, -s - 1 : -s]

        # 3. Additive Gaussian noise
        if self.cfg.gaussian_noise_std > 0.0:
            noise = self.rng.normal(0.0, self.cfg.gaussian_noise_std, size=out.shape).astype(
                np.float32
            )
            out += noise

        # 4. Low-frequency sinusoidal baseline wander
        if self.cfg.baseline_wander_amp > 0.0:
            t = np.arange(length, dtype=np.float32) / float(self.fs)
            phase = float(self.rng.uniform(0.0, 2.0 * np.pi))
            amp = float(self.rng.uniform(0.0, self.cfg.baseline_wander_amp))
            wander = (
                amp * np.sin(2.0 * np.pi * self.cfg.baseline_wander_freq_hz * t + phase)
            ).astype(np.float32)
            out += wander[None, :]

        return out[0] if was_1d else out


def corrupt_beats_with_noise(
    beats: np.ndarray,
    snr_db: float | None = None,
    baseline_wander_amp: float = 0.0,
    baseline_wander_freq_hz: float = 0.3,
    fs: int = 250,
    seed: int = 42,
) -> np.ndarray:
    """Apply deterministic Gaussian SNR noise and/or baseline wander for robustness ablations."""
    rng = np.random.default_rng(seed)
    out = beats.astype(np.float32, copy=True)
    if out.ndim != 3:
        raise ValueError(f"Expected `(N, 1, L)` beats array, got {out.shape}")

    n_beats, _, length = out.shape
    if snr_db is not None:
        sig_power = np.mean(out**2, axis=(1, 2), keepdims=True)
        noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        noise_std = np.sqrt(np.maximum(noise_power, 1e-12))
        out += (rng.normal(0.0, 1.0, size=out.shape) * noise_std).astype(np.float32)

    if baseline_wander_amp > 0.0:
        t = np.arange(length, dtype=np.float32) / float(fs)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_beats, 1, 1)).astype(np.float32)
        wander = baseline_wander_amp * np.sin(
            2.0 * np.pi * baseline_wander_freq_hz * t[None, None, :] + phases
        )
        out += wander.astype(np.float32)

    return out
