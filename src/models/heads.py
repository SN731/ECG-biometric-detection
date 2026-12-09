"""Shared 1D CNN beat encoder, positional encoding, pooling, and classification heads."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BeatConvEncoder(nn.Module):
    """Per-beat 1D CNN encoder extracting local P-QRS-T morphological features."""

    def __init__(
        self,
        base_channels: int = 32,
        depth: int = 3,
        out_dim: int = 64,
        dropout: float = 0.2,
        max_channels: int = 128,
    ) -> None:
        super().__init__()
        if depth < 1 or depth > 5:
            raise ValueError(f"cnn_depth must be between 1 and 5, got {depth}.")

        layers = []
        in_ch = 1
        ch = base_channels
        kernel_sizes = [7, 5, 3, 3, 3]
        for idx in range(depth):
            k = kernel_sizes[idx]
            pad = k // 2
            layers.append(nn.Conv1d(in_ch, ch, kernel_size=k, padding=pad, bias=False))
            layers.append(nn.BatchNorm1d(ch))
            layers.append(nn.GELU())
            if idx < depth - 1:
                layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
            if dropout > 0:
                layers.append(nn.Dropout(dropout * 0.5))
            in_ch = ch
            ch = min(ch * 2, max_channels)

        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(in_ch, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, beats: torch.Tensor) -> torch.Tensor:
        """Encode flattened beats `(M, L)` into feature vectors `(M, out_dim)`."""
        x = beats.unsqueeze(1)  # (M, 1, L)
        h = self.conv(x)  # (M, C, L')
        h = self.pool(h).squeeze(-1)  # (M, C)
        return self.proj(h)  # (M, out_dim)


class SinusoidalPositionalEncoding(nn.Module):
    """Scaled deterministic sinusoidal positional encoding over beat sequence index."""

    def __init__(self, d_model: int, max_len: int = 128, scale: float = 0.1) -> None:
        super().__init__()
        self.scale = float(scale)
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.scale * self.pe[:, :seq_len, :]


class AttentionPooling(nn.Module):
    """Learnable weighted pooling across beat embeddings `(B, N, D) -> (B, D)`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, max(16, d_model // 2)),
            nn.Tanh(),
            nn.Linear(max(16, d_model // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.score(x).squeeze(-1), dim=1)  # (B, N)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, D)
        return pooled, weights


class ClassifierHead(nn.Module):
    """Configurable Softmax or Additive Angular Margin (ArcFace) classification head.

    Why configurable?
    - Softmax is fast and stable for closed-set classification with small classes/epochs.
    - ArcFace enforces an angular margin on the hypersphere, producing tighter
      intra-subject clusters and wider inter-subject separation for open-set EER.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        head_type: str = "softmax",
        scale: float = 16.0,
        margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.head_type = head_type.lower()
        self.scale = float(scale)
        self.margin = float(margin)
        if self.head_type == "softmax":
            self.fc = nn.Linear(embed_dim, num_classes)
        elif self.head_type == "arcface":
            self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
            nn.init.xavier_uniform_(self.weight)
        else:
            raise ValueError(f"Unsupported head_type '{head_type}'; expected 'softmax' or 'arcface'.")

    def forward(self, emb: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute logits from L2-normalized embeddings `(B, embed_dim)`."""
        if self.head_type == "softmax":
            # Scale unit-norm embeddings so CrossEntropy temperature is well-conditioned
            return self.fc(emb * 8.0)

        w_norm = F.normalize(self.weight, p=2, dim=-1)
        cosine = F.linear(emb, w_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        if labels is None or not self.training:
            return cosine * self.scale

        theta = torch.acos(cosine)
        target_logits = torch.cos(theta + self.margin)
        one_hot = F.one_hot(labels.long(), num_classes=cosine.size(1)).to(cosine.dtype)
        logits = cosine * (1.0 - one_hot) + target_logits * one_hot
        return logits * self.scale


def batch_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.3,
) -> torch.Tensor:
    """Batch-hard cosine triplet loss on L2-normalized biometric embeddings `(B, D)`."""
    if embeddings.size(0) < 2:
        return embeddings.sum() * 0.0
    sim = torch.matmul(embeddings, embeddings.t())
    dist = torch.clamp(1.0 - sim, min=0.0, max=2.0)

    lbl = labels.unsqueeze(1)
    same = lbl == lbl.t()
    eye = torch.eye(embeddings.size(0), dtype=torch.bool, device=embeddings.device)
    pos_mask = same & (~eye)
    neg_mask = ~same

    # Mask invalid positives with -1 and invalid negatives with +inf
    pos_dists = dist.masked_fill(~pos_mask, -1.0)
    hardest_pos, _ = pos_dists.max(dim=1)
    has_pos = pos_mask.any(dim=1)

    neg_dists = dist.masked_fill(~neg_mask, 10.0)
    hardest_neg, _ = neg_dists.min(dim=1)
    has_neg = neg_mask.any(dim=1)

    valid = has_pos & has_neg
    if not torch.any(valid):
        return embeddings.sum() * 0.0
    return F.relu(hardest_pos[valid] - hardest_neg[valid] + float(margin)).mean()
