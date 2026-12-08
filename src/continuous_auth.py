"""Continuous ECG biometric authentication engine (Part B).

Pipeline:
  Continuous ECG stream -> sliding window -> preprocessing & R-peak segmentation
  -> N-beat CNN-Transformer embedding -> cosine similarity vs enrolled template
  -> Exponential Moving Average (EMA) trust score -> Authenticated / Uncertain / Locked
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.dataset import beats_to_sequences
from src.preprocess import preprocess_recording


@dataclass
class AuthDecision:
    time_sec: float
    raw_similarity: float
    trust_score: float
    state: str
    predicted_label: Optional[str]
    n_beats_in_window: int


def classify_trust_state(
    trust_score: float,
    threshold: float,
    uncertain_margin: float = 0.08,
) -> str:
    """Map continuous trust score to Authenticated / Uncertain / Locked."""
    if trust_score >= threshold:
        return "Authenticated"
    if trust_score >= (threshold - uncertain_margin):
        return "Uncertain"
    return "Locked"


class ContinuousAuthenticator:
    """Sliding-window continuous ECG verifier with EMA trust score smoothing."""

    def __init__(
        self,
        model: nn.Module,
        seq_len: int = 5,
        target_fs: float = 250.0,
        bandpass_low: float = 0.5,
        bandpass_high: float = 40.0,
        notch_freq: Optional[float] = None,
        beat_before_ms: float = 280.0,
        beat_after_ms: float = 440.0,
        threshold: float = 0.60,
        uncertain_margin: float = 0.08,
        ema_alpha: float = 0.35,
        id_to_sub: Optional[Dict[int, str]] = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.seq_len = int(seq_len)
        self.target_fs = float(target_fs)
        self.bandpass_low = float(bandpass_low)
        self.bandpass_high = float(bandpass_high)
        self.notch_freq = notch_freq
        self.beat_before_ms = float(beat_before_ms)
        self.beat_after_ms = float(beat_after_ms)
        self.threshold = float(threshold)
        self.uncertain_margin = float(uncertain_margin)
        self.ema_alpha = float(ema_alpha)
        self.id_to_sub = id_to_sub or {}

        self.enrolled_template: Optional[np.ndarray] = None
        self.enrolled_subject: Optional[str] = None
        self.enrolled_mean_beat: Optional[np.ndarray] = None

    @torch.no_grad()
    def _embed_sequences(self, seqs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(seqs.astype(np.float32))
        out = self.model(x)
        embs = out["embedding"].cpu().numpy()
        preds = out["logits"].argmax(dim=1).cpu().numpy()
        return embs, preds

    def enroll(
        self,
        raw_signal: np.ndarray,
        orig_fs: float,
        subject_name: str = "Enrolled_User",
    ) -> Dict[str, Any]:
        """Build L2-normalized biometric template from an enrollment ECG recording."""
        filtered, peaks, beats, qc = preprocess_recording(
            raw_signal,
            orig_fs=orig_fs,
            target_fs=self.target_fs,
            bandpass_low=self.bandpass_low,
            bandpass_high=self.bandpass_high,
            notch_freq=self.notch_freq,
            beat_before_ms=self.beat_before_ms,
            beat_after_ms=self.beat_after_ms,
        )
        if beats.shape[0] == 0:
            raise ValueError("Enrollment failed: no valid heartbeats survived preprocessing QC.")

        seqs = beats_to_sequences(beats, seq_len=self.seq_len, stride=1, pad_short=True)
        embs, _ = self._embed_sequences(seqs)
        mean_emb = np.mean(embs, axis=0)
        norm = float(np.linalg.norm(mean_emb)) + 1e-8
        self.enrolled_template = (mean_emb / norm).astype(np.float32)
        self.enrolled_subject = subject_name
        self.enrolled_mean_beat = np.mean(beats, axis=0).astype(np.float32)

        return {
            "subject": subject_name,
            "detected_peaks": int(qc["detected_peaks"]),
            "kept_beats": int(beats.shape[0]),
            "sequences_used": int(seqs.shape[0]),
            "filtered_signal": filtered,
            "r_peaks": peaks,
            "mean_beat": self.enrolled_mean_beat,
        }

    def evaluate_stream(
        self,
        raw_signal: np.ndarray,
        orig_fs: float,
        window_sec: float = 6.0,
        step_sec: float = 1.0,
    ) -> Dict[str, Any]:
        """Simulate real-time sliding-window authentication over a continuous ECG stream."""
        if self.enrolled_template is None:
            raise RuntimeError("No enrolled template found. Call enroll() first.")

        filtered, peaks, beats, qc = preprocess_recording(
            raw_signal,
            orig_fs=orig_fs,
            target_fs=self.target_fs,
            bandpass_low=self.bandpass_low,
            bandpass_high=self.bandpass_high,
            notch_freq=self.notch_freq,
            beat_before_ms=self.beat_before_ms,
            beat_after_ms=self.beat_after_ms,
            min_corr=0.40,  # Lower correlation cutoff so mixed genuine+intruder streams pass QC
        )

        total_sec = filtered.size / self.target_fs
        timeline: List[AuthDecision] = []
        ema_score: Optional[float] = None
        peak_times = peaks / self.target_fs

        t = min(window_sec, total_sec)
        while t <= total_sec + 1e-6:
            w_start = max(0.0, t - window_sec)
            in_win = np.where((peak_times >= w_start) & (peak_times <= t))[0]
            if in_win.size > 0:
                win_beats = beats[in_win]
                tail_beats = win_beats[-self.seq_len :]
                seq = beats_to_sequences(tail_beats, seq_len=self.seq_len, stride=1, pad_short=True)
                embs, preds = self._embed_sequences(seq)
                raw_sim = float(np.dot(embs[0], self.enrolled_template))
                pred_lbl = self.id_to_sub.get(int(preds[0]), f"Class_{int(preds[0])}")

                if ema_score is None:
                    ema_score = raw_sim
                else:
                    ema_score = self.ema_alpha * raw_sim + (1.0 - self.ema_alpha) * ema_score

                state = classify_trust_state(ema_score, self.threshold, self.uncertain_margin)
                timeline.append(
                    AuthDecision(
                        time_sec=round(float(t), 2),
                        raw_similarity=round(raw_sim, 4),
                        trust_score=round(float(ema_score), 4),
                        state=state,
                        predicted_label=pred_lbl,
                        n_beats_in_window=int(in_win.size),
                    )
                )
            t += step_sec

        return {
            "filtered_signal": filtered,
            "r_peaks": peaks,
            "beats": beats,
            "qc": qc,
            "timeline": timeline,
        }

    def update_trust_step(
        self,
        raw_similarity: float,
        prev_trust: Optional[float],
    ) -> Tuple[float, str]:
        """Pure single-step trust score update (used by tests & live UI stepper)."""
        if prev_trust is None:
            trust = float(raw_similarity)
        else:
            trust = self.ema_alpha * float(raw_similarity) + (1.0 - self.ema_alpha) * float(prev_trust)
        state = classify_trust_state(trust, self.threshold, self.uncertain_margin)
        return float(trust), state

    def simulate_intruder_takeover(
        self,
        genuine_signal: np.ndarray,
        intruder_signal: np.ndarray,
        orig_fs: float,
        window_sec: float = 6.0,
        step_sec: float = 1.0,
    ) -> Dict[str, Any]:
        """Concatenate genuine ECG followed by intruder ECG and measure detection latency."""
        switch_sec = float(len(genuine_signal) / orig_fs)
        combined = np.concatenate([np.asarray(genuine_signal, dtype=np.float32), np.asarray(intruder_signal, dtype=np.float32)])
        res = self.evaluate_stream(combined, orig_fs=orig_fs, window_sec=window_sec, step_sec=step_sec)

        post_switch = [d for d in res["timeline"] if d.time_sec > switch_sec]
        first_non_auth = next((d for d in post_switch if d.state != "Authenticated"), None)
        first_locked = next((d for d in post_switch if d.state == "Locked"), None)

        res["switch_sec"] = round(switch_sec, 2)
        res["time_to_flag_sec"] = (
            round(first_non_auth.time_sec - switch_sec, 2) if first_non_auth else None
        )
        res["time_to_lock_sec"] = (
            round(first_locked.time_sec - switch_sec, 2) if first_locked else None
        )
        return res
