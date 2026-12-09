"""CNN-Only baseline model: captures local beat morphology without inter-beat sequence modeling."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads import AttentionPooling, BeatConvEncoder, ClassifierHead


class CNNOnlyClassifier(nn.Module):
    """1D CNN applied independently to each beat, then pooled across the N beats."""

    def __init__(
        self,
        num_classes: int,
        cnn_channels: int = 32,
        cnn_depth: int = 3,
        max_channels: int = 128,
        d_model: int = 64,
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
        beat_weights = None
        if self.pool is not None:
            attn_pooled, beat_weights = self.pool(beat_feats)
            pooled = (
                attn_pooled
                if self.pooling_type == "attn"
                else 0.5 * beat_feats.mean(dim=1) + 0.5 * attn_pooled
            )
        else:
            pooled = beat_feats.mean(dim=1)
        emb = F.normalize(self.embed_proj(pooled), p=2, dim=-1)
        logits = self.head(emb, labels=labels)
        return {"logits": logits, "embedding": emb, "attn_weights": None, "beat_weights": beat_weights}
