"""Model factory for baseline and proposed CNN-Transformer ECG biometric architectures."""

from __future__ import annotations

import copy
from typing import Any, Dict

import torch.nn as nn

from src.models.cnn_lstm import CNNLSTMClassifier
from src.models.cnn_only import CNNOnlyClassifier
from src.models.cnn_transformer import CNNTransformerClassifier
from src.models.transformer_only import TransformerOnlyClassifier
from src.utils import count_parameters


def build_model(cfg: Dict[str, Any], num_classes: int) -> nn.Module:
    """Instantiate a configured biometric model by name."""
    mcfg = cfg["model"]
    name = mcfg["name"].lower()

    common_head = dict(
        head_type=mcfg.get("head_type", "softmax"),
        arcface_scale=float(mcfg.get("arcface_scale", 16.0)),
        arcface_margin=float(mcfg.get("arcface_margin", 0.25)),
    )

    if name == "cnn_only":
        return CNNOnlyClassifier(
            num_classes=num_classes,
            cnn_channels=int(mcfg.get("cnn_channels", 32)),
            cnn_depth=int(mcfg.get("cnn_depth", 3)),
            max_channels=int(mcfg.get("max_channels", 128)),
            d_model=int(mcfg.get("d_model", 64)),
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
            pooling_type=str(mcfg.get("pooling_type", "mean")),
            **common_head,
        )
    if name == "cnn_param_matched":
        return CNNOnlyClassifier(
            num_classes=num_classes,
            cnn_channels=int(mcfg.get("matched_cnn_channels", 40)),
            cnn_depth=int(mcfg.get("matched_cnn_depth", 4)),
            max_channels=int(mcfg.get("matched_max_channels", 144)),
            d_model=int(mcfg.get("matched_d_model", 88)),
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
            pooling_type=str(mcfg.get("pooling_type", "mean")),
            **common_head,
        )
    if name == "transformer_only":
        return TransformerOnlyClassifier(
            num_classes=num_classes,
            d_model=int(mcfg.get("d_model", 64)),
            nhead=int(mcfg.get("nhead", 4)),
            num_layers=int(mcfg.get("num_layers", 2)),
            dim_feedforward=int(mcfg.get("dim_feedforward", 128)),
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
            use_pos_encoding=bool(mcfg.get("use_pos_encoding", True)),
            **common_head,
        )
    if name == "cnn_lstm":
        return CNNLSTMClassifier(
            num_classes=num_classes,
            cnn_channels=int(mcfg.get("cnn_channels", 32)),
            cnn_depth=int(mcfg.get("cnn_depth", 3)),
            max_channels=int(mcfg.get("max_channels", 128)),
            d_model=int(mcfg.get("d_model", 64)),
            num_layers=int(mcfg.get("num_layers", 2)),
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
            pooling_type=str(mcfg.get("pooling_type", "mean")),
            **common_head,
        )
    if name == "cnn_transformer":
        return CNNTransformerClassifier(
            num_classes=num_classes,
            cnn_channels=int(mcfg.get("cnn_channels", 32)),
            cnn_depth=int(mcfg.get("cnn_depth", 3)),
            max_channels=int(mcfg.get("max_channels", 128)),
            d_model=int(mcfg.get("d_model", 64)),
            nhead=int(mcfg.get("nhead", 4)),
            num_layers=int(mcfg.get("num_layers", 2)),
            dim_feedforward=int(mcfg.get("dim_feedforward", 128)),
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
            use_pos_encoding=bool(mcfg.get("use_pos_encoding", True)),
            pooling_type=str(mcfg.get("pooling_type", "mean_attn")),
            **common_head,
        )

    raise ValueError(
        f"Unknown model name '{name}'. Expected one of: "
        "cnn_only, cnn_param_matched, transformer_only, cnn_lstm, cnn_transformer."
    )


def match_model_to_target_params(
    cfg: Dict[str, Any],
    num_classes: int,
    target_params: int,
    tolerance: float = 0.05,
) -> Dict[str, Any]:
    """Scale channel/hidden widths cleanly so `cnn_param_matched` or `cnn_lstm` stays within +/-5%."""
    out = copy.deepcopy(cfg)
    mcfg = out["model"]
    name = mcfg["name"].lower()

    cur_p = count_parameters(build_model(out, num_classes))["trainable"]
    if abs(cur_p - target_params) / max(1, target_params) <= tolerance:
        return out

    best_cfg = copy.deepcopy(out)
    best_diff = abs(cur_p - target_params)

    if name == "cnn_param_matched":
        d_vals = [64, 72, 80, 88, 96, 112, 128, 144, 160, 192, 224, 256]
        ch_vals = [24, 32, 36, 40, 44, 48, 56, 64, 72, 80, 96]
        mc_mults = [3.0, 3.6, 4.0, 4.5, 5.0]
        for ch in ch_vals:
            for mult in mc_mults:
                mc = int(round(ch * mult))
                for dm in d_vals:
                    cand = copy.deepcopy(out)
                    cand["model"]["matched_cnn_channels"] = ch
                    cand["model"]["matched_max_channels"] = mc
                    cand["model"]["matched_d_model"] = dm
                    p = count_parameters(build_model(cand, num_classes))["trainable"]
                    diff = abs(p - target_params)
                    if diff < best_diff:
                        best_diff = diff
                        best_cfg = cand
                        if diff / max(1, target_params) <= 0.015:
                            return best_cfg
    elif name == "cnn_lstm":
        nhead = max(1, int(mcfg.get("nhead", 4)))
        d_vals = [
            d for d in (32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 144, 160) if d % nhead == 0
        ]
        ch_vals = [16, 20, 24, 28, 32, 36, 40, 48, 56, 64]
        for dm in d_vals:
            for ch in ch_vals:
                for mc in (96, 128, 160, 192, 256):
                    cand = copy.deepcopy(out)
                    cand["model"]["cnn_channels"] = ch
                    cand["model"]["max_channels"] = mc
                    cand["model"]["d_model"] = dm
                    p = count_parameters(build_model(cand, num_classes))["trainable"]
                    diff = abs(p - target_params)
                    if diff < best_diff:
                        best_diff = diff
                        best_cfg = cand
                        if diff / max(1, target_params) <= 0.015:
                            return best_cfg
    elif name == "cnn_transformer":
        nhead = max(1, int(mcfg.get("nhead", 4)))
        d_vals = [d for d in (48, 56, 64, 72, 80, 96, 112, 128) if d % nhead == 0]
        ch_vals = [16, 20, 24, 28, 32, 40, 48, 56]
        for dm in d_vals:
            for ch in ch_vals:
                for mc in (96, 128, 160, 192):
                    cand = copy.deepcopy(out)
                    cand["model"]["cnn_channels"] = ch
                    cand["model"]["max_channels"] = mc
                    cand["model"]["d_model"] = dm
                    cand["model"]["dim_feedforward"] = dm * 2
                    p = count_parameters(build_model(cand, num_classes))["trainable"]
                    diff = abs(p - target_params)
                    if diff < best_diff:
                        best_diff = diff
                        best_cfg = cand
                        if diff / max(1, target_params) <= 0.015:
                            return best_cfg

    return best_cfg


def check_parameter_parity(
    configs_by_model: Dict[str, Dict[str, Any]],
    num_classes: int,
    reference_model: str = "cnn_transformer",
    tolerance: float = 0.05,
) -> Dict[str, Any]:
    """Verify compared architectures stay within +/-5% trainable parameters of reference."""
    if reference_model not in configs_by_model:
        raise ValueError(f"Reference model '{reference_model}' not present in configs_by_model.")
    counts = {
        name: count_parameters(build_model(cfg, num_classes))["trainable"]
        for name, cfg in configs_by_model.items()
    }
    ref_p = counts[reference_model]
    details = {}
    all_ok = True
    for name, p in counts.items():
        rel_diff = (p - ref_p) / max(1, ref_p)
        within = abs(rel_diff) <= tolerance
        all_ok = all_ok and within
        details[name] = {
            "trainable_params": int(p),
            "relative_diff": float(rel_diff),
            "within_tolerance": bool(within),
        }
    return {
        "reference_model": reference_model,
        "reference_params": int(ref_p),
        "tolerance": float(tolerance),
        "all_within_tolerance": bool(all_ok),
        "details": details,
    }
