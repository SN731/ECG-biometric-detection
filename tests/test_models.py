"""Unit tests for all biometric models: shapes, parameter budgets, and CPU backward pass."""

from __future__ import annotations

import pytest
import torch

from src.models import build_model
from src.utils import count_parameters


@pytest.mark.parametrize(
    "model_name,head_type,use_pos",
    [
        ("cnn_only", "softmax", True),
        ("cnn_param_matched", "softmax", True),
        ("transformer_only", "softmax", True),
        ("cnn_lstm", "softmax", True),
        ("cnn_transformer", "softmax", True),
        ("cnn_transformer", "softmax", False),
        ("cnn_transformer", "arcface", True),
    ],
)
def test_model_build_shapes_and_grad(model_name: str, head_type: str, use_pos: bool) -> None:
    cfg = {
        "model": {
            "name": model_name,
            "cnn_channels": 32,
            "cnn_depth": 3,
            "d_model": 64,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 128,
            "dropout": 0.1,
            "embed_dim": 64,
            "use_pos_encoding": use_pos,
            "head_type": head_type,
            "arcface_scale": 16.0,
            "arcface_margin": 0.25,
        }
    }
    num_classes = 12
    model = build_model(cfg, num_classes=num_classes)
    params = count_parameters(model)["trainable"]
    assert params < 1_000_000, f"{model_name} exceeded 1M parameter budget: {params}"

    # Multi-beat spatio-temporal input (B=4, N=5, L=180)
    x = torch.randn(4, 5, 180, dtype=torch.float32)
    y = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    out = model(x, labels=y)

    assert out["logits"].shape == (4, num_classes)
    assert out["embedding"].shape == (4, 64)
    norms = torch.norm(out["embedding"], p=2, dim=-1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-4)

    if model_name == "cnn_transformer":
        assert out["attn_weights"] is not None
        assert out["attn_weights"].shape == (4, 4, 5, 5)

    loss = torch.nn.functional.cross_entropy(out["logits"], y)
    loss.backward()

    # Single-beat compatibility (N=1)
    model.eval()
    with torch.no_grad():
        out_single = model(torch.randn(2, 1, 180))
    assert out_single["logits"].shape == (2, num_classes)


def test_cnn_param_matched_parity() -> None:
    base = {
        "model": {
            "name": "cnn_transformer",
            "cnn_channels": 32,
            "cnn_depth": 4,
            "d_model": 64,
            "nhead": 4,
            "num_layers": 1,
            "dim_feedforward": 128,
            "dropout": 0.2,
            "embed_dim": 64,
            "use_pos_encoding": True,
            "head_type": "softmax",
        }
    }
    p_hyb = count_parameters(build_model(base, 88))["trainable"]
    base["model"]["name"] = "cnn_param_matched"
    p_cnn = count_parameters(build_model(base, 88))["trainable"]
    rel_diff = abs(p_cnn - p_hyb) / p_hyb
    assert rel_diff < 0.05, f"Param mismatch too large: {p_cnn} vs {p_hyb} ({rel_diff:.2%})"
