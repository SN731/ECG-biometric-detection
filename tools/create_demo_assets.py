"""Bundle a tiny real PhysioNet ECG-ID sample into data/sample_demo/demo_ecg.npz for --demo mode."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import wfdb


def main() -> None:
    parser = argparse.ArgumentParser(description="Create bundled demo ECG sample from local ECG-ID files.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ecgiddb"))
    parser.add_argument("--out-path", type=Path, default=Path("data/sample_demo/demo_ecg.npz"))
    args = parser.parse_args()

    enr_rec = wfdb.rdrecord(str(args.raw_dir / "Person_01" / "rec_1"))
    gen_rec = wfdb.rdrecord(str(args.raw_dir / "Person_01" / "rec_2"))
    imp_rec = wfdb.rdrecord(str(args.raw_dir / "Person_02" / "rec_1"))

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_path,
        fs=np.float32(enr_rec.fs),
        enroll_signal=enr_rec.p_signal[:, 0].astype(np.float32),
        genuine_probe=gen_rec.p_signal[:, 0].astype(np.float32),
        intruder_probe=imp_rec.p_signal[:, 0].astype(np.float32),
        genuine_subject="Person_01",
        intruder_subject="Person_02",
    )
    print(f"[demo_assets] Saved bundled demo ECG sample -> {args.out_path}")


if __name__ == "__main__":
    main()
