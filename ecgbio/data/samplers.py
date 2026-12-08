"""Batch samplers for metric learning (P x K balanced batches)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from torch.utils.data import Sampler


class PKBatchSampler(Sampler[list[int]]):
    """Sample `p_classes` identities with `k_samples` beats each per mini-batch."""

    def __init__(
        self,
        labels: np.ndarray | list[int],
        p_classes: int = 8,
        k_samples: int = 4,
        seed: int = 42,
    ) -> None:
        self.labels = np.asarray(labels, dtype=np.int64)
        valid_mask = self.labels >= 0
        unique_classes = np.unique(self.labels[valid_mask])
        if len(unique_classes) == 0:
            raise ValueError("PKBatchSampler requires at least one valid non-negative class label.")
        self.classes = unique_classes
        self.p_classes = min(p_classes, len(self.classes))
        self.k_samples = k_samples
        self.seed = seed
        self.epoch = 0
        self.class_indices: dict[int, np.ndarray] = {
            int(c): np.where(self.labels == c)[0] for c in self.classes
        }

    def set_epoch(self, epoch: int) -> None:
        """Update epoch so shuffling varies deterministically per epoch."""
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        shuffled_classes = rng.permutation(self.classes)
        batch: list[int] = []
        for cls_id in shuffled_classes:
            indices = self.class_indices[int(cls_id)]
            replace = len(indices) < self.k_samples
            chosen = rng.choice(indices, size=self.k_samples, replace=replace)
            batch.extend(int(i) for i in chosen)
            if len(batch) == self.p_classes * self.k_samples:
                yield batch
                batch = []

    def __len__(self) -> int:
        return len(self.classes) // self.p_classes
