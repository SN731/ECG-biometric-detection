"""CNN-LSTM baseline: compares recurrent sequence modeling against Transformer attention."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads import AttentionPooling, BeatConvEncoder, ClassifierHead


class CNNLSTMClassifier(nn.Module):
    """Per-beat 1D CNN stem followed by an LSTM across the sequence of N beats."""

    def __init__(
        self,
        num_classes: int,
        cnn_channels: int = 32,
        cnn_depth: int = 3,
        max_channels: int = 128,
        d_model: int = 64,
        num_layers: int = 2,
        embed_dim: int = 64,
        dropout: float = 0.2,
        pooling_type: str = "mean",
        head_type: str = "softmax",
        arcface_scale: float = 16.0,
        arcface_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.pooling_type = str(pooling_type).lower()
        self.encoder = BeatConvEncoder(
            base_channels=cnn_channels,
            depth=cnn_depth,
            out_dim=d_model,
            dropout=dropout,
            max_channels=max_channels,
        )
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d_model)
        self.pool = AttentionPooling(d_model) if self.pooling_type in ("attn", "mean_attn") else None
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
        beat_feats = self.encoder(x.reshape(B * N, L)).reshape(B, N, -1)
        seq_out, _ = self.lstm(beat_feats)
        seq_out = self.norm(seq_out)
        beat_weights = None
        if self.pool is not None:
            attn_pooled, beat_weights = self.pool(seq_out)
            pooled = (
                attn_pooled if self.pooling_type == "attn" else 0.5 * seq_out.mean(dim=1) + 0.5 * attn_pooled
            )
        else:
            pooled = seq_out.mean(dim=1)
        emb = F.normalize(self.embed_proj(pooled), p=2, dim=-1)
        logits = self.head(emb, labels=labels)
        return {"logits": logits, "embedding": emb, "attn_weights": None, "beat_weights": beat_weights}
