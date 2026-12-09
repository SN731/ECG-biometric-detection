"""Phase A unit tests: fixed open-set partitions, cluster bootstrap, Holm correction, score fusion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.dataset import RecordingItem, build_session_splits
from src.evaluate import compute_fused_verification_eer
from src.stats import (
    decompose_partition_seed_variance,
    holm_bonferroni,
    paired_subject_bootstrap_diff,
    subject_cluster_bootstrap_ci,
)
from tools.generate_open_set_splits import create_k_fold_open_set_partitions


def test_fixed_open_set_partitions_exist_and_are_disjoint() -> None:
    splits_dir = Path("experiments/splits")
    all_test_unk = []
    for k in range(5):
        p = splits_dir / f"open_set_k{k}.json"
        assert p.exists(), f"Missing {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        known = set(data["known_subjects"])
        val_unk = set(data["val_unknown_subjects"])
        test_unk = set(data["test_unknown_subjects"])
        assert known.isdisjoint(val_unk)
        assert known.isdisjoint(test_unk)
        assert val_unk.isdisjoint(test_unk)
        assert len(known) + len(val_unk) + len(test_unk) == 88
        all_test_unk.extend(test_unk)
    # Across all 5 folds, every eligible subject serves as test_unknown once
    assert len(all_test_unk) == 88
    assert len(set(all_test_unk)) == 88


def test_build_session_splits_loads_fixed_partition() -> None:
    subs = [f"Sub_{i:02d}" for i in range(10)]
    parts = create_k_fold_open_set_partitions(subs, n_folds=5, seed=42)
    rng = np.random.default_rng(1)
    items = []
    for s in subs:
        for r in range(2):
            items.append(
                RecordingItem(
                    subject=s,
                    rec_name=f"rec_{r + 1}",
                    rec_order=r,
                    date_str="",
                    beats=rng.normal(0.0, 1.0, size=(10, 180)).astype(np.float32),
                )
            )

    tmp_path = Path("experiments/splits/_tmp_test_k0.json")
    try:
        tmp_path.write_text(json.dumps(parts[0]), encoding="utf-8")
        splits = build_session_splits(items, seq_len=5, protocol="open_set", open_set_split_path=tmp_path)
        assert splits["open_set"]["fold"] == 0
        assert splits["num_classes"] == len(parts[0]["known_subjects"])
        assert set(splits["sub_to_id"].keys()) == set(parts[0]["known_subjects"])
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_holm_bonferroni_hand_computed() -> None:
    # Sorted: 0.01 (x4=0.04), 0.03 (x3=0.09), 0.04 (x2=0.08 -> monotonic 0.09), 0.20 (x1=0.20)
    raw = [0.01, 0.04, 0.03, None, 0.20]
    adj = holm_bonferroni(raw)
    assert adj[3] is None
    assert np.isclose(adj[0], 0.04)
    assert np.isclose(adj[2], 0.09)
    assert np.isclose(adj[1], 0.09)
    assert np.isclose(adj[4], 0.20)


def test_cluster_bootstrap_ci_and_variance_decomposition() -> None:
    sub_vals = {f"S{i}": float(50 + i) for i in range(20)}
    ci = subject_cluster_bootstrap_ci(sub_vals, n_boot=500, seed=42)
    assert ci["n_subjects"] == 20
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"]

    sub_b = {f"S{i}": float(45 + i) for i in range(20)}
    diff = paired_subject_bootstrap_diff(sub_vals, sub_b, n_boot=500, seed=42)
    assert np.isclose(diff["diff_mean"], 5.0)
    assert diff["p_boot"] < 0.01

    # Partition SD vs Seed SD
    mat = {0: [10.0, 10.0], 1: [20.0, 20.0]}
    dec = decompose_partition_seed_variance(mat)
    assert np.isclose(dec["grand_mean"], 15.0)
    assert np.isclose(dec["seed_sd"], 0.0)
    assert dec["partition_sd"] > 5.0


def test_multi_sequence_score_fusion_k1_3_5_10() -> None:
    templates = {
        0: np.array([1.0, 0.0], dtype=np.float32),
        1: np.array([0.0, 1.0], dtype=np.float32),
    }
    rng = np.random.default_rng(7)
    n_seq = 12
    # Subject 0 mostly aligned with [1, 0], Subject 1 mostly aligned with [0, 1]
    emb0 = np.tile([0.9, 0.1], (n_seq, 1)) + rng.normal(0.0, 0.25, size=(n_seq, 2))
    emb1 = np.tile([0.1, 0.9], (n_seq, 1)) + rng.normal(0.0, 0.25, size=(n_seq, 2))
    embs = np.vstack([emb0, emb1]).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    labels = np.array([0] * n_seq + [1] * n_seq, dtype=np.int64)
    meta = [{"rec": "rec_2"} for _ in range(2 * n_seq)]

    res = compute_fused_verification_eer(templates, embs, labels, meta, k_values=(1, 3, 5, 10))
    assert set(res.keys()) == {"k1", "k3", "k5", "k10"}
    assert res["k10"]["eer_percent"] <= res["k1"]["eer_percent"] + 1e-6
