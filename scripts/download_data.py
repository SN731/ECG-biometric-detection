"""CLI script to download PhysioNet datasets into `data/raw/`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ecgbio.data.download import download_ecg_id, download_ptb_healthy


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ECG biometric datasets.")
    parser.add_argument(
        "--dataset",
        choices=["ecg_id", "ptb", "all"],
        default="ecg_id",
        help="Dataset to download.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Optional cap on subjects (useful for fast smoke tests).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Download a small ECG-ID subset (15 subjects) for quick verification.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    max_subs = 15 if (args.fast and args.max_subjects is None) else args.max_subjects

    if args.dataset in ("ecg_id", "all"):
        download_ecg_id(args.raw_dir, max_subjects=max_subs)
    if args.dataset in ("ptb", "all"):
        download_ptb_healthy(args.raw_dir, max_subjects=max_subs or 20)


if __name__ == "__main__":
    main()
