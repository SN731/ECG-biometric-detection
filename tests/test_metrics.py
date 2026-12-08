"""Unit tests for EER computation (hand-verified) and zero-leakage session splits."""

from __future__ import annotations

import numpy as np

from src.dataset import RecordingItem, build_session_splits
from src.evaluate import compute_eer_roc_det


def test_eer_separable_scores_is_zero() -> None:
    genuine = np.array([0.65, 0.75, 0.85, 0.95])
    impostor = np.array([0.10, 0.20, 0.30, 0.40])
    res = compute_eer_roc_det(genuine, impostor)
    assert abs(res["eer"] - 0.0) < 1e-6
    assert abs(res["auroc"] - 1.0) < 1e-6


def test_eer_hand_computed_25_percent() -> None:
    # Hand-computed check:
    # genuine  = [0.4, 0.6, 0.8, 0.9]
    # impostor = [0.1, 0.3, 0.5, 0.7]
    # At threshold ~0.55:
    #   impostor >= 0.55 -> {0.7} => FAR = 1/4 = 0.25
    #   genuine  <  0.55 -> {0.4} => FRR = 1/4 = 0.25
    # Exact EER = 0.25 (25.0%)
    genuine = np.array([0.4, 0.6, 0.8, 0.9])
    impostor = np.array([0.1, 0.3, 0.5, 0.7])
    res = compute_eer_roc_det(genuine, impostor)
    assert abs(res["eer"] - 0.25) < 0.02
    assert abs(res["eer_percent"] - 25.0) < 2.0


def test_session_splits_have_no_recording_leakage() -> None:
    rng = np.random.default_rng(7)
    items = []
    for sub in ["Person_01", "Person_02", "Person_03", "Person_04"]:
        for rec_i in range(3):
            beats = rng.normal(0.0, 1.0, size=(12, 180)).astype(np.float32)
            items.append(
                RecordingItem(
                    subject=sub,
                    rec_name=f"rec_{rec_i + 1}",
                    rec_order=rec_i,
                    date_str=f"2026-01-0{rec_i + 1}",
                    beats=beats,
                )
            )

    splits = build_session_splits(items, seq_len=5, seq_stride=1, purge_gap_beats=2, seed=42)
    _, _, tr_meta = splits["train"]
    _, _, va_meta = splits["val"]
    _, _, te_meta = splits["test"]

    tr_pairs = {(m["subject"], m["rec"]) for m in tr_meta}
    va_pairs = {(m["subject"], m["rec"]) for m in va_meta}
    te_pairs = {(m["subject"], m["rec"]) for m in te_meta}

    assert tr_pairs.isdisjoint(va_pairs)
    assert tr_pairs.isdisjoint(te_pairs)
    assert va_pairs.isdisjoint(te_pairs)
