"""CNN-LSTM baseline: compares recurrent sequence modeling against Transformer attention."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads import BeatConvEncoder, ClassifierHead


class CNNLSTMClassifier(nn.Module):
    """Per-beat 1D CNN stem followed by an LSTM across the sequence of N beats."""

    def __init__(
        self,
        num_classes: int,
        cnn_channels: int = 32,
        cnn_depth: int = 3,
        d_model: int = 64,
        num_layers: int = 2,
        embed_dim: int = 64,
        dropout: float = 0.2,
        head_type: str = "softmax",
        arcface_scale: float = 16.0,
        arcface_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = BeatConvEncoder(
            base_channels=cnn_channels,
            depth=cnn_depth,
            out_dim=d_model,
            dropout=dropout,
        )
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d_model)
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
        pooled = self.norm(seq_out.mean(dim=1))
        emb = F.normalize(self.embed_proj(pooled), p=2, dim=-1)
        logits = self.head(emb, labels=labels)
        return {"logits": logits, "embedding": emb, "attn_weights": None}
