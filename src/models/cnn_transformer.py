"""Proposed Hybrid CNN-Transformer for Spatio-Temporal ECG Biometric Recognition.

Architecture:
1) Per-beat 1D CNN encoder extracts local morphological features (P, QRS, T waveforms).
2) Sinusoidal positional encoding preserves temporal ordering across the N beats.
3) Multi-head self-attention Transformer encoder models inter-beat dynamics and drift.
4) Attention pooling aggregates beat representations into an L2-normalized biometric embedding.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads import (
    AttentionPooling,
    BeatConvEncoder,
    ClassifierHead,
    SinusoidalPositionalEncoding,
)


class _EncoderBlock(nn.Module):
    """Pre-norm Transformer encoder layer that exposes multi-head attention weights."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        nx = self.norm1(x)
        attn_out, attn_weights = self.attn(nx, nx, nx, need_weights=True, average_attn_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights  # attn_weights: (B, nhead, N, N)


class CNNTransformerClassifier(nn.Module):
    """Hybrid CNN-Transformer model with configurable ablations and attention export."""

    def __init__(
        self,
        num_classes: int,
        cnn_channels: int = 32,
        cnn_depth: int = 3,
        max_channels: int = 128,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        embed_dim: int = 64,
        dropout: float = 0.2,
        use_pos_encoding: bool = True,
        pooling_type: str = "mean_attn",
        head_type: str = "softmax",
        arcface_scale: float = 16.0,
        arcface_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.use_pos_encoding = bool(use_pos_encoding)
        self.pooling_type = str(pooling_type).lower()
        self.encoder = BeatConvEncoder(
            base_channels=cnn_channels,
            depth=cnn_depth,
            out_dim=d_model,
            dropout=dropout,
            max_channels=max_channels,
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=128)
        self.layers = nn.ModuleList(
            [_EncoderBlock(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.pool = AttentionPooling(d_model)
        self.embed_proj = nn.Linear(d_model, embed_dim)
        self.head = ClassifierHead(
            embed_dim=embed_dim,
            num_classes=num_classes,
            head_type=head_type,
            scale=arcface_scale,
            margin=arcface_margin,
        )

    def forward(
        self, x: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> Dict[str, Optional[torch.Tensor]]:
        B, N, L = x.shape
        h_cnn = self.encoder(x.reshape(B * N, L)).reshape(B, N, -1)
        h = self.pos_enc(h_cnn) if self.use_pos_encoding else h_cnn

        last_attn = None
        for layer in self.layers:
            h, last_attn = layer(h)

        # Residual fusion preserves fine-grained CNN beat morphology while adding temporal context
        h = self.norm(h_cnn + h)
        attn_pooled, beat_weights = self.pool(h)
        if self.pooling_type == "mean":
            pooled = h.mean(dim=1)
        elif self.pooling_type == "attn":
            pooled = attn_pooled
        else:
            pooled = 0.5 * h.mean(dim=1) + 0.5 * attn_pooled
        emb = F.normalize(self.embed_proj(pooled), p=2, dim=-1)
        logits = self.head(emb, labels=labels)
        return {
            "logits": logits,
            "embedding": emb,
            "attn_weights": last_attn,  # (B, nhead, N, N)
            "beat_weights": beat_weights,  # (B, N)
        }
