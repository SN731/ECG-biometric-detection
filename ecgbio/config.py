"""Pydantic v2 configuration schema, YAML loader, and run metadata utilities."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ProjectConfig(BaseModel):
    """Global project and experiment-tracking settings."""

    name: str = "ecg-biometric-recognition"
    seed: int = 42
    deterministic: bool = True
    device: Literal["auto", "cpu", "cuda"] = "auto"
    output_dir: Path = Path("experiments/results")
    fast_mode: bool = False
    track_tensorboard: bool = True
    track_wandb: bool = False
    wandb_project: str = "ecg-biometric"


class DataConfig(BaseModel):
    """Dataset selection, resampling, lead, and session-definition settings."""

    dataset: Literal["ecg_id", "ptb", "mitdb_nsr"] = "ecg_id"
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    target_fs: int = Field(250, ge=100, le=1000)
    lead_index: int = Field(0, ge=0)
    session_definition: Literal["recording_index", "date_from_header"] = "recording_index"
    min_beats_per_session: int = Field(5, ge=1)
    multi_beat_context: int = Field(1, ge=1, le=10)


class PreprocessingConfig(BaseModel):
    """Shared deterministic signal preprocessing configuration."""

    bandpass_enabled: bool = True
    bandpass_low_hz: float = Field(0.5, gt=0.0)
    bandpass_high_hz: float = Field(40.0, gt=0.0)
    bandpass_order: int = Field(4, ge=1, le=8)
    norm_method: Literal["zscore", "robust", "none"] = "zscore"
    r_peak_detector: Literal["xqrs", "neurokit2", "pantompkins"] = "xqrs"
    window_before_ms: float = Field(400.0, gt=0.0)
    window_after_ms: float = Field(800.0, gt=0.0)
    log_next_r_peak_overlap: bool = True

    @model_validator(mode="after")
    def _validate_bandpass_bounds(self) -> PreprocessingConfig:
        if self.bandpass_low_hz >= self.bandpass_high_hz:
            raise ValueError("bandpass_low_hz must be strictly less than bandpass_high_hz")
        return self

    def window_before_samples(self, fs: int) -> int:
        """Return number of samples before R-peak at sampling rate `fs`."""
        return round(self.window_before_ms * fs / 1000.0)

    def window_after_samples(self, fs: int) -> int:
        """Return number of samples after R-peak at sampling rate `fs`."""
        return round(self.window_after_ms * fs / 1000.0)

    def beat_length_samples(self, fs: int) -> int:
        """Return total single-beat window length in samples at sampling rate `fs`."""
        return self.window_before_samples(fs) + self.window_after_samples(fs)


class QualityControlConfig(BaseModel):
    """Beat-level signal quality filtering rules."""

    enabled: bool = True
    min_template_corr: float = Field(0.8, ge=0.0, le=1.0)
    template_corr_window_frac: tuple[float, float] = (0.125, 0.70)
    max_abs_zscore: float = Field(12.0, gt=0.0)
    rr_min_ms: float = Field(300.0, gt=0.0)
    rr_max_ms: float = Field(2000.0, gt=0.0)
    flatline_std_min: float = Field(1e-5, ge=0.0)
    clipping_abs_max: float | None = None

    @model_validator(mode="after")
    def _validate_rr_bounds(self) -> QualityControlConfig:
        if self.rr_min_ms >= self.rr_max_ms:
            raise ValueError("rr_min_ms must be strictly less than rr_max_ms")
        lo, hi = self.template_corr_window_frac
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError("template_corr_window_frac must satisfy 0 <= lo < hi <= 1")
        return self


class AugmentationConfig(BaseModel):
    """Training-only ECG augmentation settings."""

    enabled: bool = True
    gaussian_noise_std: float = Field(0.02, ge=0.0)
    scale_range: tuple[float, float] = (0.9, 1.1)
    time_shift_max_samples: int = Field(5, ge=0)
    baseline_wander_amp: float = Field(0.05, ge=0.0)
    baseline_wander_freq_hz: float = Field(0.3, gt=0.0)

    @model_validator(mode="after")
    def _validate_scale_range(self) -> AugmentationConfig:
        low, high = self.scale_range
        if low <= 0.0 or low > high:
            raise ValueError("scale_range must satisfy 0 < low <= high")
        return self


class ModelConfig(BaseModel):
    """Backbone, embedding, and Transformer configuration."""

    arch: Literal["cnn", "cnn_param_matched", "hybrid"] = "hybrid"
    in_channels: int = Field(1, ge=1)
    conv_channels: list[int] = Field(default_factory=lambda: [32, 64, 128])
    conv_kernels: list[int] = Field(default_factory=lambda: [7, 5, 3])
    pool_size: int = Field(2, ge=1)
    dropout: float = Field(0.2, ge=0.0, lt=1.0)
    embedding_dim: int = Field(128, ge=16)
    l2_normalize: bool = True
    target_params: int | None = Field(default=None, ge=1000)
    auto_match_params: bool = False
    param_match_tolerance: float = Field(0.05, gt=0.0, le=0.5)
    # Transformer parameters (used by hybrid)
    d_model: int = Field(128, ge=16)
    nhead: int = Field(4, ge=1)
    num_layers: int = Field(2, ge=1)
    dim_feedforward: int = Field(256, ge=32)
    pos_encoding: Literal["sinusoidal", "learned", "none"] = "sinusoidal"
    pooling: Literal["attn", "cls", "mean"] = "attn"
    pre_ln: bool = True

    @model_validator(mode="after")
    def _validate_architecture(self) -> ModelConfig:
        if len(self.conv_channels) == 0:
            raise ValueError("conv_channels must not be empty")
        if len(self.conv_channels) != len(self.conv_kernels):
            raise ValueError("conv_channels and conv_kernels must have the same length")
        if self.arch == "hybrid" and self.d_model % self.nhead != 0:
            raise ValueError("d_model must be divisible by nhead for hybrid architecture")
        return self


class TrainingConfig(BaseModel):
    """Optimization, batch sampling, and loss settings."""

    epochs: int = Field(60, ge=1)
    batch_size: int = Field(32, ge=2)
    sampler: Literal["standard", "pk"] = "pk"
    pk_p: int = Field(8, ge=2)
    pk_k: int = Field(4, ge=2)
    optimizer: Literal["adamw", "adam"] = "adamw"
    lr: float = Field(5e-4, gt=0.0)
    weight_decay: float = Field(1e-4, ge=0.0)
    scheduler: Literal["cosine", "step", "none"] = "cosine"
    grad_clip_norm: float = Field(1.0, gt=0.0)
    early_stopping_patience: int = Field(10, ge=1)
    loss: Literal["ce", "triplet", "arcface", "ce_triplet"] = "ce_triplet"
    triplet_margin: float = Field(0.3, gt=0.0)
    triplet_mining: Literal["batch_hard", "batch_all"] = "batch_hard"
    ce_weight: float = Field(1.0, ge=0.0)
    triplet_weight: float = Field(1.0, ge=0.0)
    arcface_scale: float = Field(30.0, gt=0.0)
    arcface_margin: float = Field(0.3, ge=0.0)


class EvaluationConfig(BaseModel):
    """Evaluation split ratios, purge gaps, and statistical settings."""

    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44, 45, 46])
    closed_set_train_ratio: float = Field(0.70, gt=0.0, lt=1.0)
    closed_set_val_ratio: float = Field(0.15, gt=0.0, lt=1.0)
    closed_set_test_ratio: float | None = None
    purge_gap_beats: int = Field(2, ge=0)
    cross_session_val_ratio: float = Field(0.20, gt=0.0, lt=0.5)
    k_folds: int = Field(5, ge=2)
    open_set_known_ratio: float = Field(0.70, gt=0.0, lt=1.0)
    open_set_val_unknown_ratio: float = Field(0.15, gt=0.0, lt=1.0)
    open_set_test_unknown_ratio: float = Field(0.15, gt=0.0, lt=1.0)
    fusion_beat_counts: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    target_fars: list[float] = Field(default_factory=lambda: [0.01, 0.001])
    open_set_scoring: Literal["max_cosine", "max_softmax", "energy"] = "max_cosine"
    bootstrap_resamples: int = Field(1000, ge=50)

    @model_validator(mode="after")
    def _validate_ratios(self) -> EvaluationConfig:
        derived_test = 1.0 - self.closed_set_train_ratio - self.closed_set_val_ratio
        if self.closed_set_test_ratio is None:
            self.closed_set_test_ratio = round(derived_test, 6)
        if self.closed_set_test_ratio <= 0.0:
            raise ValueError("closed_set_test_ratio must be positive")
        closed_sum = (
            self.closed_set_train_ratio + self.closed_set_val_ratio + self.closed_set_test_ratio
        )
        if not math.isclose(closed_sum, 1.0, abs_tol=1e-4):
            raise ValueError(
                f"closed_set train/val/test ratios must sum to 1.0, got {closed_sum:.6f}"
            )

        open_sum = (
            self.open_set_known_ratio
            + self.open_set_val_unknown_ratio
            + self.open_set_test_unknown_ratio
        )
        if not math.isclose(open_sum, 1.0, abs_tol=1e-4):
            raise ValueError(
                "open_set known/val_unknown/test_unknown ratios must sum to 1.0, "
                f"got {open_sum:.6f}"
            )
        return self


class ExperimentConfig(BaseModel):
    """Top-level configuration composed from base + overrides."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    quality_control: QualityControlConfig = Field(default_factory=QualityControlConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)


class ClosedSetProtocolConfig(BaseModel):
    enabled: bool = True
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    purge_gap_beats: int = Field(2, ge=0)
    split_strategy: Literal["temporal_contiguous"] = "temporal_contiguous"
    top_k: list[int] = Field(default_factory=lambda: [1, 3, 5])

    @model_validator(mode="after")
    def _validate_sum(self) -> ClosedSetProtocolConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(total, 1.0, abs_tol=1e-4):
            raise ValueError(f"closed_set ratios must sum to 1.0, got {total:.6f}")
        return self


class CrossSessionProtocolConfig(BaseModel):
    enabled: bool = True
    directions: list[str] = Field(default_factory=lambda: ["A->B", "B->A"])
    enrol_val_ratio: float = Field(0.20, gt=0.0, lt=0.5)
    purge_gap_beats: int = Field(2, ge=0)
    probe_used_for_tuning: Literal[False] = False
    evaluate_all_session_gaps: bool = True


class VerificationProtocolConfig(BaseModel):
    enabled: bool = True
    distance_metric: Literal["cosine"] = "cosine"
    fusion_beat_counts: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    target_fars: list[float] = Field(default_factory=lambda: [0.01, 0.001])
    threshold_selection_split: Literal["val"] = "val"


def _default_scoring_rules() -> list[Literal["max_cosine", "max_softmax", "energy"]]:
    return ["max_cosine", "max_softmax", "energy"]


class OpenSetProtocolConfig(BaseModel):
    enabled: bool = True
    k_folds: int = Field(5, ge=2)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44])
    known_ratio: float = 0.70
    val_unknown_ratio: float = 0.15
    test_unknown_ratio: float = 0.15
    train_on_known_only: Literal[True] = True
    threshold_selection_split: Literal["val"] = "val"
    scoring_rules: list[Literal["max_cosine", "max_softmax", "energy"]] = Field(
        default_factory=_default_scoring_rules
    )

    @model_validator(mode="after")
    def _validate_sum(self) -> OpenSetProtocolConfig:
        total = self.known_ratio + self.val_unknown_ratio + self.test_unknown_ratio
        if not math.isclose(total, 1.0, abs_tol=1e-4):
            raise ValueError(f"open_set ratios must sum to 1.0, got {total:.6f}")
        return self


class NoiseRobustnessProtocolConfig(BaseModel):
    snr_db_levels: list[int] = Field(default_factory=lambda: [20, 15, 10, 5, 0])
    baseline_wander_amps: list[float] = Field(default_factory=lambda: [0.0, 0.1, 0.25, 0.5])


class EnrollmentSensitivityProtocolConfig(BaseModel):
    num_beats: list[int] = Field(default_factory=lambda: [1, 5, 10, 30])


class ProtocolsSpec(BaseModel):
    splits_dir: Path = Path("experiments/splits")
    closed_set: ClosedSetProtocolConfig = Field(default_factory=ClosedSetProtocolConfig)
    cross_session: CrossSessionProtocolConfig = Field(default_factory=CrossSessionProtocolConfig)
    verification: VerificationProtocolConfig = Field(default_factory=VerificationProtocolConfig)
    open_set: OpenSetProtocolConfig = Field(default_factory=OpenSetProtocolConfig)
    noise_robustness: NoiseRobustnessProtocolConfig = Field(
        default_factory=NoiseRobustnessProtocolConfig
    )
    enrollment_sensitivity: EnrollmentSensitivityProtocolConfig = Field(
        default_factory=EnrollmentSensitivityProtocolConfig
    )


class ProtocolConfigFile(BaseModel):
    """Wrapper matching top-level `protocols:` key in `configs/protocols.yaml`."""

    protocols: ProtocolsSpec


class RunMetadata(BaseModel):
    """Provenance metadata recorded alongside every experiment artifact."""

    timestamp_utc: str
    config_hash: str
    git_commit_hash: str
    git_dirty: bool
    python_version: str
    platform: str
    package_versions: dict[str, str]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` onto a copy of `base`."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
    return loaded


def load_config(
    base_path: str | Path = Path("configs/base.yaml"),
    override_paths: list[str | Path] | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> ExperimentConfig:
    """Load `base_path`, apply YAML and CLI overrides, and validate with Pydantic v2."""
    merged = _read_yaml_dict(Path(base_path))
    for path in override_paths or []:
        merged = deep_merge(merged, _read_yaml_dict(Path(path)))
    if cli_overrides:
        merged = deep_merge(merged, cli_overrides)
    return ExperimentConfig.model_validate(merged)


def load_protocols_config(
    path: str | Path = Path("configs/protocols.yaml"),
) -> ProtocolsSpec:
    """Load and validate evaluation protocol definitions."""
    data = _read_yaml_dict(Path(path))
    return ProtocolConfigFile.model_validate(data).protocols


def compute_config_hash(cfg: BaseModel) -> str:
    """Compute a deterministic SHA-256 hex digest for a Pydantic config."""
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _get_git_state(repo_root: Path | None = None) -> tuple[str, bool]:
    cwd = str(repo_root) if repo_root else None
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        status = (
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        return commit, bool(status)
    except Exception:
        return "uncommitted", True


def collect_run_metadata(
    cfg: BaseModel,
    repo_root: Path | None = None,
    packages: tuple[str, ...] = (
        "torch",
        "numpy",
        "scipy",
        "scikit-learn",
        "pandas",
        "wfdb",
        "neurokit2",
        "pydantic",
        "onnxruntime",
    ),
) -> RunMetadata:
    """Collect config hash, git commit hash, and installed package versions."""
    commit, dirty = _get_git_state(repo_root=repo_root)
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"

    return RunMetadata(
        timestamp_utc=datetime.now(UTC).isoformat(),
        config_hash=compute_config_hash(cfg),
        git_commit_hash=commit,
        git_dirty=dirty,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        package_versions=versions,
    )
