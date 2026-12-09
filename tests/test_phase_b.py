"""Phase B unit tests: sweep sampler, cohort separation, parameter parity, augmentation, secondary protocol."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dataset import (
    RecordingItem,
    augment_ecg_sequence,
    build_session_splits,
    load_cohort_subjects,
)
from src.models import build_model, check_parameter_parity, match_model_to_target_params
from src.models.heads import batch_hard_triplet_loss
from src.utils import count_parameters, load_config
from tools.run_sweeps import ALL_MODELS, SHARED_SPACE, apply_trial_to_config, sample_trial_configs


def test_search_space_sampler_equal_budget_and_shared_space() -> None:
    by_model = {m: sample_trial_configs(m, n_trials=20, search_seed=42) for m in ALL_MODELS}
    for m, trials in by_model.items():
        assert len(trials) == 20, f"{m} did not receive exact 20 trials"

    # Shared hyperparameters must be identical per trial across all 5 architectures
    shared_keys = list(SHARED_SPACE.keys())
    ref = by_model[ALL_MODELS[0]]
    for m in ALL_MODELS[1:]:
        for i in range(20):
            for k in shared_keys:
                assert by_model[m][i][k] == ref[i][k], f"Mismatch on shared key {k} for {m} trial {i}"

    # Sequence lengths N in {5, 10, 20} all forward cleanly
    base_cfg = load_config("configs/default.yaml")
    for m in ALL_MODELS:
        hp = by_model[m][0]
        for seq_n in (5, 10, 20):
            hp_n = {**hp, "seq_len": seq_n}
            cfg = apply_trial_to_config(base_cfg, hp_n, cohort_json="experiments/splits/tuning_cohort.json")
            model = build_model(cfg, num_classes=20)
            x = torch.randn(2, seq_n, 180, dtype=torch.float32)
            out = model(x)
            assert out["logits"].shape == (2, 20)
            assert out["embedding"].shape == (2, 64)


def test_cohort_separation_zero_overlap() -> None:
    cohort_path = Path("experiments/splits/tuning_cohort.json")
    assert cohort_path.exists()
    data = json.loads(cohort_path.read_text(encoding="utf-8"))
    tuning = load_cohort_subjects(cohort_path, "tuning")
    final = load_cohort_subjects(cohort_path, "final")

    assert len(tuning) == 20
    assert len(final) == 68
    assert set(tuning).isdisjoint(set(final))
    assert len(set(tuning) | set(final)) == 88

    # Build synthetic recordings for all 88 subjects and ensure zero cross-cohort mixing
    rng = np.random.default_rng(7)
    items = []
    for sub in data["tuning_subjects"] + data["final_subjects"]:
        for r in range(2):
            items.append(
                RecordingItem(
                    subject=sub,
                    rec_name=f"rec_{r + 1}",
                    rec_order=r,
                    date_str="",
                    beats=rng.normal(0.0, 1.0, size=(16, 180)).astype(np.float32),
                )
            )

    tun_splits = build_session_splits(items, seq_len=5, include_subjects=tuning)
    fin_splits = build_session_splits(items, seq_len=5, include_subjects=final)

    tun_subs_seen = set(tun_splits["sub_to_id"].keys())
    fin_subs_seen = set(fin_splits["sub_to_id"].keys())
    assert tun_subs_seen == set(tuning)
    assert fin_subs_seen == set(final)
    assert tun_subs_seen.isdisjoint(fin_subs_seen)


@pytest.mark.parametrize(
    "num_layers,d_model,nhead,use_pos,pooling",
    [
        (1, 64, 4, True, "mean_attn"),
        (2, 96, 4, True, "attn"),
        (3, 64, 2, False, "mean"),
        (2, 128, 8, True, "mean_attn"),
    ],
)
def test_parameter_parity_after_hyperparam_choice(
    num_layers: int,
    d_model: int,
    nhead: int,
    use_pos: bool,
    pooling: str,
) -> None:
    base_cfg = load_config("configs/default.yaml")
    num_classes = 68

    hyb_cfg = json.loads(json.dumps(base_cfg))
    hyb_cfg["model"].update(
        {
            "name": "cnn_transformer",
            "cnn_depth": 4,
            "cnn_channels": 32,
            "d_model": d_model,
            "dim_feedforward": d_model * 2,
            "num_layers": num_layers,
            "nhead": nhead,
            "use_pos_encoding": use_pos,
            "pooling_type": pooling,
        }
    )
    target_p = count_parameters(build_model(hyb_cfg, num_classes))["trainable"]

    matched_cfg = json.loads(json.dumps(base_cfg))
    matched_cfg["model"].update({"name": "cnn_param_matched", "matched_cnn_depth": 4, "pooling_type": "mean"})
    matched_cfg = match_model_to_target_params(matched_cfg, num_classes, target_p, tolerance=0.05)

    lstm_cfg = json.loads(json.dumps(base_cfg))
    lstm_cfg["model"].update({"name": "cnn_lstm", "cnn_depth": 4, "num_layers": 2, "pooling_type": "mean"})
    lstm_cfg = match_model_to_target_params(lstm_cfg, num_classes, target_p, tolerance=0.05)

    parity = check_parameter_parity(
        {
            "cnn_param_matched": matched_cfg,
            "cnn_lstm": lstm_cfg,
            "cnn_transformer": hyb_cfg,
        },
        num_classes=num_classes,
        reference_model="cnn_transformer",
        tolerance=0.05,
    )
    assert parity["all_within_tolerance"], f"Parity check failed: {parity}"


def test_training_augmentation_and_secondary_2rec_protocol() -> None:
    rng = np.random.default_rng(123)
    seq = rng.normal(0.0, 1.0, size=(10, 180)).astype(np.float32)
    aug = augment_ecg_sequence(seq, rng)
    assert aug.shape == seq.shape
    assert np.all(np.isfinite(aug))
    assert not np.allclose(aug, seq)

    # Check triplet loss forward + backward
    embs = torch.nn.functional.normalize(torch.randn(8, 64, requires_grad=True), p=2, dim=-1)
    lbls = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    tl = batch_hard_triplet_loss(embs, lbls, margin=0.3)
    assert tl.item() >= 0.0
    tl.backward()

    # Secondary 2-recording enrollment protocol check (rec_0 + rec_1 enroll -> rec_2+ test)
    items = []
    for sid, n_recs in [("S_only2", 2), ("S_threeA", 3), ("S_threeB", 4)]:
        for r in range(n_recs):
            items.append(
                RecordingItem(
                    subject=sid,
                    rec_name=f"rec_{r + 1}",
                    rec_order=r,
                    date_str="",
                    beats=rng.normal(0.0, 1.0, size=(16, 180)).astype(np.float32),
                )
            )
    splits = build_session_splits(items, seq_len=5, protocol="cross_session", enroll_recs=2)
    assert splits["enroll_recs"] == 2
    assert set(splits["sub_to_id"].keys()) == {"S_threeA", "S_threeB"}
    enroll_recs_seen = {m["rec"] for m in splits["enroll"][2]}
    test_recs_seen = {m["rec"] for m in splits["test"][2]}
    assert enroll_recs_seen == {"rec_1", "rec_2"}
    assert test_recs_seen.isdisjoint({"rec_1", "rec_2"})
    assert test_recs_seen == {"rec_3", "rec_4"}
