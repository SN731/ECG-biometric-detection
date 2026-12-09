"""Generate 5 fixed subject-disjoint open-set partitions under experiments/splits/open_set_k{0..4}.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import _natural_sort_key, build_or_load_cache
from src.utils import load_config


def create_k_fold_open_set_partitions(
    subjects: List[str],
    n_folds: int = 5,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Partition subjects into `n_folds` deterministic folds:
    fold k uses fold[k] as test_unknown, fold[(k+1)%K] as val_unknown, and remaining as known.
    """
    if len(subjects) < n_folds:
        raise ValueError(
            f"Need at least {n_folds} subjects for {n_folds}-fold open-set splits, got {len(subjects)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = list(sorted(subjects, key=_natural_sort_key))
    rng.shuffle(shuffled)

    folds: List[List[str]] = [[] for _ in range(n_folds)]
    for idx, sub in enumerate(shuffled):
        folds[idx % n_folds].append(sub)

    partitions: List[Dict[str, object]] = []
    for k in range(n_folds):
        test_unk = sorted(folds[k], key=_natural_sort_key)
        val_unk = sorted(folds[(k + 1) % n_folds], key=_natural_sort_key)
        known: List[str] = []
        for f_idx in range(n_folds):
            if f_idx not in (k, (k + 1) % n_folds):
                known.extend(folds[f_idx])
        known = sorted(known, key=_natural_sort_key)
        partitions.append(
            {
                "fold": k,
                "n_folds": n_folds,
                "seed": seed,
                "n_total_eligible": len(shuffled),
                "known_subjects": known,
                "val_unknown_subjects": val_unk,
                "test_unknown_subjects": test_unk,
            }
        )
    return partitions


def main() -> None:
    parser = argparse.ArgumentParser(description="Create fixed 5-fold open-set partitions.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/splits"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    items, _ = build_or_load_cache(cfg)
    by_sub: Dict[str, int] = {}
    for it in items:
        by_sub[it.subject] = by_sub.get(it.subject, 0) + 1
    eligible = sorted([s for s, cnt in by_sub.items() if cnt >= 2], key=_natural_sort_key)

    partitions = create_k_fold_open_set_partitions(eligible, n_folds=5, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for part in partitions:
        out_path = args.out_dir / f"open_set_k{part['fold']}.json"
        out_path.write_text(json.dumps(part, indent=2), encoding="utf-8")
        print(
            f"[splits] Wrote {out_path} | known={len(part['known_subjects'])} "
            f"| val_unk={len(part['val_unknown_subjects'])} | test_unk={len(part['test_unknown_subjects'])}"
        )


if __name__ == "__main__":
    main()
