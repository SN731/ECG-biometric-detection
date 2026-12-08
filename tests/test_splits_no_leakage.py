"""Strict no-leakage tests for closed-set, cross-session, and open-set splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from ecgbio.data.splits import (
    SampleRef,
    SplitBundle,
    make_closed_set_splits,
    make_cross_session_splits,
    make_open_set_kfold_splits,
    verify_no_cross_session_leakage,
    verify_no_open_set_leakage,
    verify_no_temporal_leakage,
)


def _synthetic_beat_counts(n_subjects: int = 10, n_beats: int = 30) -> dict[str, dict[str, int]]:
    return {
        f"Person_{i:02d}": {"session_A": n_beats, "session_B": n_beats}
        for i in range(1, n_subjects + 1)
    }


def test_closed_set_temporal_split_and_purge_gap(tmp_path: Path) -> None:
    counts = _synthetic_beat_counts(n_subjects=6, n_beats=25)
    bundle = make_closed_set_splits(
        counts, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, purge_gap_beats=2
    )
    verify_no_temporal_leakage(bundle)

    # Save & reload roundtrip
    out_file = tmp_path / "closed_set.json"
    bundle.save(out_file)
    reloaded = SplitBundle.load(out_file)
    verify_no_temporal_leakage(reloaded)
    assert len(reloaded.subject_to_idx) == 6

    # Confirm failure when purge gap is violated
    bad = SplitBundle(
        protocol="closed_set",
        purge_gap_beats=2,
        subject_to_idx={"Person_01": 0},
        train=[
            SampleRef("Person_01", "session_A", 0, 0),
            SampleRef("Person_01", "session_A", 5, 0),
        ],
        val=[SampleRef("Person_01", "session_A", 6, 0)],  # gap is 0 < 2
        test=[SampleRef("Person_01", "session_A", 12, 0)],
    )
    with pytest.raises(AssertionError, match="Purge gap violated"):
        verify_no_temporal_leakage(bad)


def test_cross_session_never_uses_probe_for_tuning() -> None:
    counts = _synthetic_beat_counts(n_subjects=8, n_beats=20)
    bundle = make_cross_session_splits(
        counts,
        enrol_session="session_A",
        probe_session="session_B",
        enrol_val_ratio=0.20,
        purge_gap_beats=2,
    )
    verify_no_cross_session_leakage(bundle)
    assert all(r.session_id == "session_A" for r in bundle.train)
    assert all(r.session_id == "session_A" for r in bundle.val)
    assert all(r.session_id == "session_B" for r in bundle.test)

    # Inject probe sample into validation -> must fail assertion
    leaked = SplitBundle(
        protocol="cross_session",
        purge_gap_beats=2,
        subject_to_idx=bundle.subject_to_idx,
        train=bundle.train,
        val=[SampleRef("Person_01", "session_B", 0, 0)],
        test=bundle.test,
        metadata=bundle.metadata,
    )
    with pytest.raises(AssertionError, match="came from session 'session_B'"):
        verify_no_cross_session_leakage(leaked)


def test_open_set_kfold_zero_subject_overlap() -> None:
    counts = _synthetic_beat_counts(n_subjects=20, n_beats=24)
    folds = make_open_set_kfold_splits(
        counts,
        k_folds=5,
        known_ratio=0.70,
        val_unknown_ratio=0.15,
        test_unknown_ratio=0.15,
        purge_gap_beats=2,
        seed=42,
    )
    assert len(folds) == 5
    for fold in folds:
        verify_no_open_set_leakage(fold)
        known = set(fold.metadata["known_subjects"])
        val_unk = set(fold.metadata["val_unknown_subjects"])
        test_unk = set(fold.metadata["test_unknown_subjects"])
        assert len(known) == 14
        assert len(val_unk) == 3
        assert len(test_unk) == 3
        assert set(fold.subject_to_idx.keys()) == known

    # Inject an unknown subject into training -> must fail assertion
    bad_fold = folds[0]
    unk_sub = bad_fold.metadata["test_unknown_subjects"][0]
    leaked_fold = SplitBundle(
        protocol="open_set",
        purge_gap_beats=bad_fold.purge_gap_beats,
        subject_to_idx=bad_fold.subject_to_idx,
        train=bad_fold.train + [SampleRef(unk_sub, "session_A", 0, -1)],
        val=bad_fold.val,
        test=bad_fold.test,
        metadata=bad_fold.metadata,
    )
    with pytest.raises(AssertionError, match="Unknown subjects leaked"):
        verify_no_open_set_leakage(leaked_fold)
