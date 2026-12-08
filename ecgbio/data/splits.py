"""Leakage-free split generators and invariant validators for Protocols A, B, and D."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SampleRef:
    """Pointer to a single beat (or multi-beat window) inside processed subject-session data."""

    subject_id: str
    session_id: str
    beat_pos: int  # 0-based temporal index in the session beat sequence
    label: int


@dataclass
class SplitBundle:
    """Named train/val/test splits plus metadata and subject label map."""

    protocol: str
    purge_gap_beats: int
    subject_to_idx: dict[str, int]
    train: list[SampleRef]
    val: list[SampleRef]
    test: list[SampleRef]
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "protocol": self.protocol,
            "purge_gap_beats": self.purge_gap_beats,
            "subject_to_idx": self.subject_to_idx,
            "metadata": self.metadata,
            "train": [asdict(s) for s in self.train],
            "val": [asdict(s) for s in self.val],
            "test": [asdict(s) for s in self.test],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> SplitBundle:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            protocol=payload["protocol"],
            purge_gap_beats=int(payload["purge_gap_beats"]),
            subject_to_idx={str(k): int(v) for k, v in payload["subject_to_idx"].items()},
            metadata=payload.get("metadata", {}),
            train=[SampleRef(**item) for item in payload["train"]],
            val=[SampleRef(**item) for item in payload["val"]],
            test=[SampleRef(**item) for item in payload["test"]],
        )


def _split_temporal_indices(
    n_items: int,
    train_ratio: float,
    val_ratio: float,
    purge_gap_beats: int,
) -> tuple[range, range, range] | None:
    """Split `[0, n_items)` into `[train | purge | val | purge | test]` ranges."""
    min_required = 3 + 2 * purge_gap_beats
    if n_items < min_required:
        return None

    usable = n_items - 2 * purge_gap_beats
    n_train = max(1, int(math.floor(usable * train_ratio)))
    n_val = max(1, int(math.floor(usable * val_ratio)))
    n_test = usable - n_train - n_val
    if n_test < 1:
        if n_train > 1:
            n_train -= 1
            n_test = 1
        else:
            return None

    train_start = 0
    train_end = n_train
    val_start = train_end + purge_gap_beats
    val_end = val_start + n_val
    test_start = val_end + purge_gap_beats
    test_end = n_items
    if test_start >= test_end:
        return None

    return range(train_start, train_end), range(val_start, val_end), range(test_start, test_end)


def _split_enrolment_train_val(
    n_items: int,
    val_ratio: float,
    purge_gap_beats: int,
) -> tuple[range, range] | None:
    """Split enrolment session `[0, n_items)` into `[train | purge | val]`."""
    if n_items < 2 + purge_gap_beats:
        return None
    usable = n_items - purge_gap_beats
    n_val = max(1, int(round(usable * val_ratio)))
    n_train = usable - n_val
    if n_train < 1:
        return None
    train_range = range(0, n_train)
    val_range = range(n_train + purge_gap_beats, n_items)
    if len(val_range) == 0:
        return None
    return train_range, val_range


def make_closed_set_splits(
    beat_counts: dict[str, dict[str, int]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float | None = None,
    purge_gap_beats: int = 2,
    session_id: str = "session_A",
) -> SplitBundle:
    """Create temporal contiguous within-session splits with purge gaps (Protocol A)."""
    derived_test = round(1.0 - train_ratio - val_ratio, 6) if test_ratio is None else test_ratio
    if not math.isclose(train_ratio + val_ratio + derived_test, 1.0, abs_tol=1e-4):
        raise ValueError("Closed-set train/val/test ratios must sum to 1.0")

    eligible_subjects = []
    per_sub_ranges: dict[str, tuple[range, range, range]] = {}
    for sub_id in sorted(beat_counts.keys()):
        n_beats = beat_counts[sub_id].get(session_id, 0)
        ranges = _split_temporal_indices(n_beats, train_ratio, val_ratio, purge_gap_beats)
        if ranges is not None:
            eligible_subjects.append(sub_id)
            per_sub_ranges[sub_id] = ranges

    subject_to_idx = {sub_id: idx for idx, sub_id in enumerate(eligible_subjects)}
    train: list[SampleRef] = []
    val: list[SampleRef] = []
    test: list[SampleRef] = []
    for sub_id in eligible_subjects:
        label = subject_to_idx[sub_id]
        tr_r, va_r, te_r = per_sub_ranges[sub_id]
        train.extend(SampleRef(sub_id, session_id, pos, label) for pos in tr_r)
        val.extend(SampleRef(sub_id, session_id, pos, label) for pos in va_r)
        test.extend(SampleRef(sub_id, session_id, pos, label) for pos in te_r)

    bundle = SplitBundle(
        protocol="closed_set",
        purge_gap_beats=purge_gap_beats,
        subject_to_idx=subject_to_idx,
        train=train,
        val=val,
        test=test,
        metadata={
            "session_id": session_id,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": derived_test,
            "n_subjects": len(eligible_subjects),
        },
    )
    verify_no_temporal_leakage(bundle)
    return bundle


def make_cross_session_splits(
    beat_counts: dict[str, dict[str, int]],
    enrol_session: str = "session_A",
    probe_session: str = "session_B",
    enrol_val_ratio: float = 0.20,
    purge_gap_beats: int = 2,
) -> SplitBundle:
    """Create cross-session split (Protocol B) tuning ONLY on `enrol_session`."""
    if enrol_session == probe_session:
        raise ValueError("enrol_session and probe_session must differ for cross-session evaluation")

    eligible_subjects = []
    per_sub_enrol: dict[str, tuple[range, range]] = {}
    for sub_id in sorted(beat_counts.keys()):
        n_enrol = beat_counts[sub_id].get(enrol_session, 0)
        n_probe = beat_counts[sub_id].get(probe_session, 0)
        if n_probe < 1:
            continue
        enrol_ranges = _split_enrolment_train_val(n_enrol, enrol_val_ratio, purge_gap_beats)
        if enrol_ranges is not None:
            eligible_subjects.append(sub_id)
            per_sub_enrol[sub_id] = enrol_ranges

    subject_to_idx = {sub_id: idx for idx, sub_id in enumerate(eligible_subjects)}
    train: list[SampleRef] = []
    val: list[SampleRef] = []
    test: list[SampleRef] = []
    for sub_id in eligible_subjects:
        label = subject_to_idx[sub_id]
        tr_r, va_r = per_sub_enrol[sub_id]
        n_probe = beat_counts[sub_id][probe_session]
        train.extend(SampleRef(sub_id, enrol_session, pos, label) for pos in tr_r)
        val.extend(SampleRef(sub_id, enrol_session, pos, label) for pos in va_r)
        test.extend(SampleRef(sub_id, probe_session, pos, label) for pos in range(n_probe))

    bundle = SplitBundle(
        protocol="cross_session",
        purge_gap_beats=purge_gap_beats,
        subject_to_idx=subject_to_idx,
        train=train,
        val=val,
        test=test,
        metadata={
            "enrol_session": enrol_session,
            "probe_session": probe_session,
            "enrol_val_ratio": enrol_val_ratio,
            "probe_used_for_tuning": False,
            "n_subjects": len(eligible_subjects),
        },
    )
    verify_no_cross_session_leakage(bundle)
    return bundle


def make_open_set_kfold_splits(
    beat_counts: dict[str, dict[str, int]],
    k_folds: int = 5,
    known_ratio: float = 0.70,
    val_unknown_ratio: float = 0.15,
    test_unknown_ratio: float = 0.15,
    purge_gap_beats: int = 2,
    closed_train_ratio: float = 0.70,
    closed_val_ratio: float = 0.15,
    seed: int = 42,
    session_id: str = "session_A",
) -> list[SplitBundle]:
    """Create `k_folds` subject-disjoint open-set splits (70/15/15 known/val-unk/test-unk)."""
    if not math.isclose(known_ratio + val_unknown_ratio + test_unknown_ratio, 1.0, abs_tol=1e-4):
        raise ValueError("Open-set known/val_unknown/test_unknown ratios must sum to 1.0")

    eligible = [
        sub_id
        for sub_id in sorted(beat_counts.keys())
        if _split_temporal_indices(
            beat_counts[sub_id].get(session_id, 0),
            closed_train_ratio,
            closed_val_ratio,
            purge_gap_beats,
        )
        is not None
    ]
    if len(eligible) < max(3, k_folds):
        raise ValueError(
            f"Need at least {max(3, k_folds)} eligible subjects for {k_folds}-fold open-set split, "
            f"found {len(eligible)}"
        )

    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(eligible))
    n_total = len(shuffled)
    n_unk_total = max(2, round(n_total * (val_unknown_ratio + test_unknown_ratio)))
    n_val_unk = max(
        1, round(n_unk_total * (val_unknown_ratio / (val_unknown_ratio + test_unknown_ratio)))
    )
    n_test_unk = max(1, n_unk_total - n_val_unk)
    n_unk_total = n_val_unk + n_test_unk
    if n_unk_total >= n_total:
        raise ValueError("Not enough subjects to keep at least one known subject.")

    folds: list[SplitBundle] = []
    stride = max(1, n_total // k_folds)
    for fold_idx in range(k_folds):
        offset = (fold_idx * stride) % n_total
        rotated = shuffled[offset:] + shuffled[:offset]
        val_unknown = sorted(rotated[:n_val_unk])
        test_unknown = sorted(rotated[n_val_unk : n_val_unk + n_test_unk])
        known = sorted(rotated[n_val_unk + n_test_unk :])

        subject_to_idx = {sub_id: idx for idx, sub_id in enumerate(known)}
        train: list[SampleRef] = []
        val: list[SampleRef] = []
        test: list[SampleRef] = []
        for sub_id in known:
            label = subject_to_idx[sub_id]
            ranges = _split_temporal_indices(
                beat_counts[sub_id][session_id],
                closed_train_ratio,
                closed_val_ratio,
                purge_gap_beats,
            )
            assert ranges is not None
            tr_r, va_r, te_r = ranges
            train.extend(SampleRef(sub_id, session_id, pos, label) for pos in tr_r)
            val.extend(SampleRef(sub_id, session_id, pos, label) for pos in va_r)
            test.extend(SampleRef(sub_id, session_id, pos, label) for pos in te_r)

        # Append unknown subjects ONLY to val (val_unknown) and test (test_unknown) with label -1
        for sub_id in val_unknown:
            n_beats = beat_counts[sub_id][session_id]
            val.extend(SampleRef(sub_id, session_id, pos, -1) for pos in range(n_beats))
        for sub_id in test_unknown:
            n_beats = beat_counts[sub_id][session_id]
            test.extend(SampleRef(sub_id, session_id, pos, -1) for pos in range(n_beats))

        bundle = SplitBundle(
            protocol="open_set",
            purge_gap_beats=purge_gap_beats,
            subject_to_idx=subject_to_idx,
            train=train,
            val=val,
            test=test,
            metadata={
                "fold": fold_idx,
                "seed": seed,
                "session_id": session_id,
                "known_subjects": known,
                "val_unknown_subjects": val_unknown,
                "test_unknown_subjects": test_unknown,
                "train_on_known_only": True,
            },
        )
        verify_no_open_set_leakage(bundle)
        folds.append(bundle)

    return folds


def verify_no_temporal_leakage(bundle: SplitBundle) -> None:
    """Assert zero overlap and strict purge gaps between train, val, and test segments."""
    by_key: dict[tuple[str, str], dict[str, list[int]]] = {}
    for split_name, items in (("train", bundle.train), ("val", bundle.val), ("test", bundle.test)):
        for ref in items:
            key = (ref.subject_id, ref.session_id)
            by_key.setdefault(key, {"train": [], "val": [], "test": []})[split_name].append(
                ref.beat_pos
            )

    gap = bundle.purge_gap_beats
    for key, split_pos in by_key.items():
        tr, va, te = split_pos["train"], split_pos["val"], split_pos["test"]
        if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
            raise AssertionError(f"Beat index overlap detected for {key}")
        if tr and va and (max(tr) + gap >= min(va)):
            raise AssertionError(
                f"Purge gap violated between train and val for {key}: "
                f"max(train)={max(tr)}, min(val)={min(va)}, gap={gap}"
            )
        if va and te and (max(va) + gap >= min(te)):
            raise AssertionError(
                f"Purge gap violated between val and test for {key}: "
                f"max(val)={max(va)}, min(test)={min(te)}, gap={gap}"
            )


def verify_no_cross_session_leakage(bundle: SplitBundle) -> None:
    """Assert probe session is never used in train/val and enrol slices obey purge gap."""
    enrol_session = bundle.metadata.get("enrol_session")
    probe_session = bundle.metadata.get("probe_session")
    if not enrol_session or not probe_session or enrol_session == probe_session:
        raise AssertionError("Invalid enrol/probe session metadata in cross-session split")
    if bundle.metadata.get("probe_used_for_tuning") is not False:
        raise AssertionError("probe_used_for_tuning must be False")

    for ref in bundle.train + bundle.val:
        if ref.session_id != enrol_session:
            raise AssertionError(
                f"Tuning/training sample {ref} came from session '{ref.session_id}' != '{enrol_session}'"
            )
    for ref in bundle.test:
        if ref.session_id != probe_session:
            raise AssertionError(
                f"Test sample {ref} came from session '{ref.session_id}' != '{probe_session}'"
            )
    verify_no_temporal_leakage(bundle)


def verify_no_open_set_leakage(bundle: SplitBundle) -> None:
    """Assert strict subject disjointness across known, val_unknown, and test_unknown."""
    known = set(bundle.metadata.get("known_subjects", []))
    val_unk = set(bundle.metadata.get("val_unknown_subjects", []))
    test_unk = set(bundle.metadata.get("test_unknown_subjects", []))

    if known & val_unk or known & test_unk or val_unk & test_unk:
        raise AssertionError("Subject overlap detected among known/val_unknown/test_unknown sets")
    if set(bundle.subject_to_idx.keys()) != known:
        raise AssertionError("Classifier subject_to_idx must cover known subjects only")

    train_subjects = {r.subject_id for r in bundle.train}
    if not train_subjects.issubset(known):
        raise AssertionError(f"Unknown subjects leaked into training set: {train_subjects - known}")
    if any(r.label < 0 for r in bundle.train):
        raise AssertionError("Negative (unknown) label found in training split")

    val_subjects = {r.subject_id for r in bundle.val}
    test_subjects = {r.subject_id for r in bundle.test}
    if val_subjects & test_unk:
        raise AssertionError("test_unknown subjects leaked into validation split")
    if test_subjects & val_unk:
        raise AssertionError("val_unknown subjects leaked into test split")

    # Also verify known subjects obey temporal purge gap across train/val/test
    known_only = SplitBundle(
        protocol="open_set_known_temporal_check",
        purge_gap_beats=bundle.purge_gap_beats,
        subject_to_idx=bundle.subject_to_idx,
        train=[r for r in bundle.train if r.subject_id in known],
        val=[r for r in bundle.val if r.subject_id in known],
        test=[r for r in bundle.test if r.subject_id in known],
    )
    verify_no_temporal_leakage(known_only)
