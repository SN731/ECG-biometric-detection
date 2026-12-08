"""Transformer-Only baseline: patch embedding + Transformer encoder without CNN stem."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads import AttentionPooling, ClassifierHead, SinusoidalPositionalEncoding


class TransformerOnlyClassifier(nn.Module):
    """Pure Transformer operating on beat waveform patches across the N-beat sequence."""

    def __init__(
        self,
        num_classes: int,
        patch_size: int = 15,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        embed_dim: int = 64,
        dropout: float = 0.2,
        use_pos_encoding: bool = True,
        head_type: str = "softmax",
        arcface_scale: float = 16.0,
        arcface_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.use_pos_encoding = use_pos_encoding
        self.patch_proj = nn.Sequential(
            nn.Linear(patch_size, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=512)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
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
        rem = L % self.patch_size
        if rem != 0:
            x = F.pad(x, (0, self.patch_size - rem))
            L = x.size(-1)
        patches_per_beat = L // self.patch_size
        tokens = x.reshape(B, N * patches_per_beat, self.patch_size)
        h = self.patch_proj(tokens)
        if self.use_pos_encoding:
            h = self.pos_enc(h)
        h = self.transformer(h)
        pooled, _ = self.pool(h)
        emb = F.normalize(self.embed_proj(pooled), p=2, dim=-1)
        logits = self.head(emb, labels=labels)
        return {"logits": logits, "embedding": emb, "attn_weights": None}
