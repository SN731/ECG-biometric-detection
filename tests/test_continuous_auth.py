"""Unit tests for continuous authentication EMA trust score and intruder takeover logic."""

from __future__ import annotations

import numpy as np
import torch

from src.continuous_auth import ContinuousAuthenticator, classify_trust_state
from src.models import build_model


def _synthetic_stream(duration_sec: float = 12.0, fs: float = 250.0, bpm: float = 70.0) -> np.ndarray:
    t = np.arange(0, int(duration_sec * fs)) / fs
    rr = 60.0 / bpm
    sig = np.zeros_like(t, dtype=np.float32)
    for rt in np.arange(0.6, duration_sec - 0.6, rr):
        sig += 1.3 * np.exp(-(((t - rt) / 0.012) ** 2))
        sig += 0.25 * np.exp(-(((t - (rt + 0.22)) / 0.04) ** 2))
    return sig.astype(np.float32)


def test_trust_state_classification_and_ema() -> None:
    assert classify_trust_state(0.70, threshold=0.60, uncertain_margin=0.08) == "Authenticated"
    assert classify_trust_state(0.55, threshold=0.60, uncertain_margin=0.08) == "Uncertain"
    assert classify_trust_state(0.45, threshold=0.60, uncertain_margin=0.08) == "Locked"

    cfg = {
        "model": {
            "name": "cnn_transformer",
            "cnn_channels": 16,
            "cnn_depth": 2,
            "d_model": 32,
            "nhead": 2,
            "num_layers": 1,
            "dim_feedforward": 64,
            "embed_dim": 32,
        }
    }
    model = build_model(cfg, num_classes=4)
    auth = ContinuousAuthenticator(model, seq_len=5, threshold=0.60, uncertain_margin=0.08, ema_alpha=0.5)

    t1, s1 = auth.update_trust_step(0.80, prev_trust=None)
    assert abs(t1 - 0.80) < 1e-6 and s1 == "Authenticated"

    t2, s2 = auth.update_trust_step(0.30, prev_trust=t1)
    # 0.5 * 0.30 + 0.5 * 0.80 = 0.55 -> Uncertain
    assert abs(t2 - 0.55) < 1e-6 and s2 == "Uncertain"

    t3, s3 = auth.update_trust_step(0.20, prev_trust=t2)
    # 0.5 * 0.20 + 0.5 * 0.55 = 0.375 -> Locked
    assert abs(t3 - 0.375) < 1e-6 and s3 == "Locked"


def test_enroll_and_stream_pipeline() -> None:
    torch.manual_seed(0)
    cfg = {
        "model": {
            "name": "cnn_transformer",
            "cnn_channels": 16,
            "cnn_depth": 2,
            "d_model": 32,
            "nhead": 2,
            "num_layers": 1,
            "dim_feedforward": 64,
            "embed_dim": 32,
        }
    }
    model = build_model(cfg, num_classes=4)
    auth = ContinuousAuthenticator(model, seq_len=4, threshold=0.60, ema_alpha=0.4)

    gen = _synthetic_stream(10.0, fs=250.0, bpm=70.0)
    imp = _synthetic_stream(10.0, fs=250.0, bpm=95.0)
    enr_info = auth.enroll(gen, orig_fs=250.0, subject_name="User_01")
    assert enr_info["kept_beats"] >= 5

    res = auth.simulate_intruder_takeover(gen, imp, orig_fs=250.0, window_sec=5.0, step_sec=1.0)
    assert len(res["timeline"]) >= 5
    assert res["switch_sec"] == 10.0
