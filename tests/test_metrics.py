"""Unit tests for EER computation (hand-verified) and strictly leak-free splits."""

from __future__ import annotations

import numpy as np
import pytest

from src.dataset import RecordingItem, build_session_splits
from src.evaluate import compute_eer_roc_det


def test_eer_separable_scores_is_zero() -> None:
    genuine = np.array([0.65, 0.75, 0.85, 0.95])
    impostor = np.array([0.10, 0.20, 0.30, 0.40])
    res = compute_eer_roc_det(genuine, impostor)
    assert abs(res["eer"] - 0.0) < 1e-6
    assert abs(res["auroc"] - 1.0) < 1e-6


def test_eer_hand_computed_25_percent() -> None:
    genuine = np.array([0.4, 0.6, 0.8, 0.9])
    impostor = np.array([0.1, 0.3, 0.5, 0.7])
    res = compute_eer_roc_det(genuine, impostor)
    assert abs(res["eer"] - 0.25) < 0.02
    assert abs(res["eer_percent"] - 25.0) < 2.0


def _make_dummy_items(n_subs: int = 10, recs_per_sub: int = 4) -> list[RecordingItem]:
    rng = np.random.default_rng(7)
    items = []
    for s in range(n_subs):
        sub = f"Person_{s + 1:02d}"
        for rec_i in range(recs_per_sub):
            beats = rng.normal(0.0, 1.0, size=(14, 180)).astype(np.float32)
            items.append(
                RecordingItem(
                    subject=sub,
                    rec_name=f"rec_{rec_i + 1}",
                    rec_order=rec_i,
                    date_str=f"2026-01-0{rec_i + 1}",
                    beats=beats,
                )
            )
    return items


@pytest.mark.parametrize("protocol", ["closed_set", "cross_session", "open_set"])
def test_zero_recording_overlap_across_protocols(protocol: str) -> None:
    items = _make_dummy_items(n_subs=10, recs_per_sub=4)
    splits = build_session_splits(
        items, seq_len=5, seq_stride=1, purge_gap_beats=2, seed=42, protocol=protocol
    )

    _, _, tr_meta = splits["train"]
    _, _, va_meta = splits["val"]
    _, _, te_meta = splits["test"]
    _, _, pr_meta = splits["probe"]

    tr_pairs = {(m["subject"], m["rec"]) for m in tr_meta}
    va_pairs = {(m["subject"], m["rec"]) for m in va_meta}
    te_pairs = {(m["subject"], m["rec"]) for m in te_meta}
    pr_pairs = {(m["subject"], m["rec"]) for m in pr_meta}

    # Probe and Test must NEVER overlap with Train or Val!
    assert tr_pairs.isdisjoint(te_pairs)
    assert va_pairs.isdisjoint(te_pairs)
    assert tr_pairs.isdisjoint(pr_pairs)
    assert va_pairs.isdisjoint(pr_pairs)

    if protocol == "open_set":
        # Unknown subjects must NEVER appear in train, val, or enroll!
        known = set(splits["open_set"]["known_subjects"])
        val_unk = set(splits["open_set"]["val_unknown_subjects"])
        test_unk = set(splits["open_set"]["test_unknown_subjects"])
        assert known.isdisjoint(val_unk)
        assert known.isdisjoint(test_unk)
        assert val_unk.isdisjoint(test_unk)
        train_subs = {m["subject"] for m in tr_meta}
        val_subs = {m["subject"] for m in va_meta}
        assert train_subs == known
        assert val_subs <= known
        assert splits["num_classes"] == len(known)
