"""Create fixed 20/68 tuning vs final evaluation subject split under experiments/splits/tuning_cohort.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import _natural_sort_key, build_or_load_cache
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Create fixed 20/68 tuning/final subject split.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--n-tuning", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-path", type=Path, default=Path("experiments/splits/tuning_cohort.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    items, _ = build_or_load_cache(cfg)
    by_sub: Dict[str, int] = {}
    for it in items:
        by_sub[it.subject] = by_sub.get(it.subject, 0) + 1
    eligible = sorted([s for s, cnt in by_sub.items() if cnt >= 2], key=_natural_sort_key)
    if len(eligible) <= args.n_tuning:
        raise ValueError(f"Need > {args.n_tuning} eligible subjects, found {len(eligible)}.")

    rng = np.random.default_rng(args.seed)
    shuffled = list(eligible)
    rng.shuffle(shuffled)
    tuning_subs = sorted(shuffled[: args.n_tuning], key=_natural_sort_key)
    final_subs = sorted(shuffled[args.n_tuning :], key=_natural_sort_key)

    payload = {
        "seed": args.seed,
        "n_total_eligible": len(eligible),
        "n_tuning": len(tuning_subs),
        "n_final": len(final_subs),
        "tuning_subjects": tuning_subs,
        "final_subjects": final_subs,
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[tuning_split] Wrote {args.out_path} | tuning={len(tuning_subs)} | final={len(final_subs)}")


if __name__ == "__main__":
    main()
