"""PyTorch Dataset wrappers for single-beat and multi-beat ECG windows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class BeatDatasetRecords:
    """In-memory container of beat windows aligned with subject/session provenance."""

    beats: np.ndarray  # shape: (N, 1, L)
    labels: np.ndarray  # shape: (N,), -1 for unknown subjects
    subject_ids: list[str]
    session_ids: list[str]
    beat_positions: np.ndarray  # temporal beat index within (subject_id, session_id)


class ECGBeatDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset returning `(beat_tensor, label_tensor)` pairs."""

    def __init__(
        self,
        beats: np.ndarray,
        labels: np.ndarray,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if len(beats) != len(labels):
            raise ValueError(f"Length mismatch: beats={len(beats)} vs labels={len(labels)}")
        self.beats = np.asarray(beats, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.beats)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.beats[idx]
        if self.transform is not None:
            x = self.transform(x)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.tensor(
            int(self.labels[idx]), dtype=torch.long
        )
