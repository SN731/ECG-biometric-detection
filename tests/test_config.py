"""Unit tests for Pydantic v2 config schema, YAML loading, and run metadata."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ecgbio.config import (
    EvaluationConfig,
    ExperimentConfig,
    ModelConfig,
    PreprocessingConfig,
    collect_run_metadata,
    compute_config_hash,
    load_config,
    load_protocols_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def test_load_base_and_model_configs() -> None:
    base_cfg = load_config(CONFIGS_DIR / "base.yaml")
    assert base_cfg.data.target_fs == 250
    assert base_cfg.data.session_definition == "recording_index"
    assert base_cfg.preprocessing.window_before_ms == 400.0
    assert base_cfg.preprocessing.window_after_ms == 800.0
    assert base_cfg.preprocessing.beat_length_samples(250) == 300
    assert base_cfg.preprocessing.beat_length_samples(500) == 600
    assert base_cfg.evaluation.closed_set_test_ratio == pytest.approx(0.15)
    assert base_cfg.evaluation.purge_gap_beats == 2

    cnn_cfg = load_config(CONFIGS_DIR / "base.yaml", [CONFIGS_DIR / "cnn.yaml"])
    assert cnn_cfg.model.arch == "cnn"
    assert cnn_cfg.model.auto_match_params is False

    matched_cfg = load_config(CONFIGS_DIR / "base.yaml", [CONFIGS_DIR / "cnn_param_matched.yaml"])
    assert matched_cfg.model.arch == "cnn_param_matched"
    assert matched_cfg.model.auto_match_params is True
    assert matched_cfg.model.target_params == 300000
    assert matched_cfg.model.param_match_tolerance == pytest.approx(0.05)

    hybrid_fast = load_config(
        CONFIGS_DIR / "base.yaml",
        [CONFIGS_DIR / "hybrid.yaml", CONFIGS_DIR / "fast.yaml"],
    )
    assert hybrid_fast.project.fast_mode is True
    assert hybrid_fast.project.device == "cpu"
    assert hybrid_fast.training.epochs == 3


def test_load_protocols_config() -> None:
    proto = load_protocols_config(CONFIGS_DIR / "protocols.yaml")
    assert proto.closed_set.split_strategy == "temporal_contiguous"
    assert proto.closed_set.purge_gap_beats >= 1
    assert proto.cross_session.probe_used_for_tuning is False
    assert proto.open_set.train_on_known_only is True
    assert (
        proto.open_set.known_ratio
        + proto.open_set.val_unknown_ratio
        + proto.open_set.test_unknown_ratio
    ) == pytest.approx(1.0)


def test_closed_set_test_ratio_derived_and_validated() -> None:
    ev = EvaluationConfig(closed_set_train_ratio=0.6, closed_set_val_ratio=0.2)
    assert ev.closed_set_test_ratio == pytest.approx(0.2)

    with pytest.raises(ValidationError):
        EvaluationConfig(
            closed_set_train_ratio=0.7,
            closed_set_val_ratio=0.2,
            closed_set_test_ratio=0.2,
        )

    with pytest.raises(ValidationError):
        EvaluationConfig(
            open_set_known_ratio=0.7,
            open_set_val_unknown_ratio=0.2,
            open_set_test_unknown_ratio=0.2,
        )


def test_preprocessing_and_model_validators() -> None:
    with pytest.raises(ValidationError):
        PreprocessingConfig(bandpass_low_hz=45.0, bandpass_high_hz=40.0)

    with pytest.raises(ValidationError):
        ModelConfig(arch="hybrid", d_model=128, nhead=3)

    with pytest.raises(ValidationError):
        ModelConfig(conv_channels=[32, 64], conv_kernels=[5])


def test_config_hash_and_run_metadata() -> None:
    cfg_a = ExperimentConfig()
    cfg_b = ExperimentConfig()
    assert compute_config_hash(cfg_a) == compute_config_hash(cfg_b)

    cfg_c = cfg_a.model_copy(update={"project": cfg_a.project.model_copy(update={"seed": 99})})
    assert compute_config_hash(cfg_a) != compute_config_hash(cfg_c)

    meta = collect_run_metadata(cfg_a, repo_root=REPO_ROOT)
    assert len(meta.config_hash) == 64
    assert "pydantic" in meta.package_versions
    assert meta.package_versions["pydantic"] != "not-installed"
