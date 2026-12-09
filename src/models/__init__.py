"""Model factory for baseline and proposed CNN-Transformer ECG biometric architectures."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from src.models.cnn_lstm import CNNLSTMClassifier
from src.models.cnn_only import CNNOnlyClassifier
from src.models.cnn_transformer import CNNTransformerClassifier
from src.models.transformer_only import TransformerOnlyClassifier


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
            d_model=int(mcfg.get("d_model", 64)),
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
            **common_head,
        )
    if name == "cnn_param_matched":
        return CNNOnlyClassifier(
            num_classes=num_classes,
            cnn_channels=40,
            cnn_depth=4,
            max_channels=144,
            d_model=88,
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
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
            d_model=int(mcfg.get("d_model", 64)),
            num_layers=int(mcfg.get("num_layers", 2)),
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
            **common_head,
        )
    if name == "cnn_transformer":
        return CNNTransformerClassifier(
            num_classes=num_classes,
            cnn_channels=int(mcfg.get("cnn_channels", 32)),
            cnn_depth=int(mcfg.get("cnn_depth", 3)),
            d_model=int(mcfg.get("d_model", 64)),
            nhead=int(mcfg.get("nhead", 4)),
            num_layers=int(mcfg.get("num_layers", 2)),
            dim_feedforward=int(mcfg.get("dim_feedforward", 128)),
            embed_dim=int(mcfg.get("embed_dim", 64)),
            dropout=float(mcfg.get("dropout", 0.2)),
            use_pos_encoding=bool(mcfg.get("use_pos_encoding", True)),
            **common_head,
        )

    raise ValueError(
        f"Unknown model name '{name}'. Expected one of: "
        "cnn_only, transformer_only, cnn_lstm, cnn_transformer."
    )
