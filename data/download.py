"""Windows-friendly PhysioNet ECG dataset downloader & real-file statistics reporter.

Primary dataset: PhysioNet ECG-ID Database (`ecgiddb`)
Secondary dataset (generalization): PhysioNet PTB Diagnostic ECG (`ptbdb`, healthy controls)
Note on CYBHi: CYBHi is not hosted on PhysioNet's WFDB servers (it is a ~464 MB archive on Zenodo).
Therefore, this script downloads `ecgiddb` (and optionally `ptbdb` healthy controls) via `wfdb`,
skips already-downloaded records, and prints verified statistics directly from local files.
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import wfdb


def _group_records_by_subject(records: List[str]) -> Dict[str, List[str]]:
    """Group PhysioNet relative record paths like 'Person_01/rec_1' by subject folder."""
    grouped: Dict[str, List[str]] = {}
    for rec in records:
        parts = rec.replace("\\", "/").split("/")
        if len(parts) >= 2:
            grouped.setdefault(parts[0], []).append("/".join(parts))
    return grouped


def _natural_sort_key(text: str) -> List[object]:
    """Sort strings naturally so rec_2 precedes rec_10."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def download_ecgiddb(
    raw_root: Path,
    max_subjects: Optional[int] = None,
    max_records_per_subject: Optional[int] = None,
) -> Path:
    """Download PhysioNet ECG-ID (`ecgiddb`) records, skipping files already present."""
    target_dir = raw_root / "ecgiddb"
    target_dir.mkdir(parents=True, exist_ok=True)

    print("[download] Fetching record list for 'ecgiddb' from PhysioNet...")
    all_records = wfdb.get_record_list("ecgiddb")
    by_subject = _group_records_by_subject(all_records)
    subjects = sorted(by_subject.keys(), key=_natural_sort_key)

    if max_subjects is not None:
        subjects = subjects[:max_subjects]

    missing_records: List[str] = []
    total_selected = 0
    for sub in subjects:
        recs = sorted(by_subject[sub], key=_natural_sort_key)
        if max_records_per_subject is not None:
            recs = recs[:max_records_per_subject]
        for rec in recs:
            total_selected += 1
            hea_path = target_dir / f"{rec}.hea"
            dat_path = target_dir / f"{rec}.dat"
            if not (hea_path.exists() and dat_path.exists()):
                missing_records.append(rec)

    if missing_records:
        print(
            f"[download] Downloading {len(missing_records)}/{total_selected} missing "
            f"ECG-ID records across {len(subjects)} subjects via wfdb.dl_files..."
        )
        batch_size = 25
        for start in range(0, len(missing_records), batch_size):
            batch = missing_records[start : start + batch_size]
            files = []
            for rec in batch:
                files.extend([f"{rec}.hea", f"{rec}.dat"])
            wfdb.dl_files("ecgiddb", dl_dir=str(target_dir), files=files, keep_subdirs=True, overwrite=False)
            done = min(start + batch_size, len(missing_records))
            print(f"[download] Progress: {done}/{len(missing_records)} records downloaded.")
    else:
        print(
            f"[download] All {total_selected} requested ECG-ID records "
            f"({len(subjects)} subjects) already exist locally. Skipping download."
        )

    return target_dir


def _fetch_ptb_controls() -> List[str]:
    """Fetch official PTB CONTROLS record list from PhysioNet."""
    url = "https://physionet.org/files/ptbdb/1.0.0/CONTROLS"
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        return [line.strip() for line in text.splitlines() if line.strip()]
    except Exception as exc:
        print(f"[download] Warning: failed to fetch PTB CONTROLS file ({exc}).")
        return []


def download_ptbdb_healthy(
    raw_root: Path,
    max_subjects: Optional[int] = 20,
    multi_session_only: bool = True,
) -> Path:
    """Download healthy control records from PhysioNet PTB Diagnostic ECG (`ptbdb`)."""
    target_dir = raw_root / "ptbdb"
    target_dir.mkdir(parents=True, exist_ok=True)

    controls = _fetch_ptb_controls()
    if not controls:
        print("[download] Falling back to filtering 'ptbdb' record list...")
        controls = [r for r in wfdb.get_record_list("ptbdb") if r.startswith("patient")]

    by_subject = _group_records_by_subject(controls)
    subjects = sorted(by_subject.keys(), key=_natural_sort_key)
    if multi_session_only:
        subjects = [s for s in subjects if len(by_subject[s]) >= 2]
    if max_subjects is not None:
        subjects = subjects[:max_subjects]

    missing_records: List[str] = []
    total_selected = 0
    for sub in subjects:
        for rec in sorted(by_subject[sub], key=_natural_sort_key):
            total_selected += 1
            hea_path = target_dir / f"{rec}.hea"
            dat_path = target_dir / f"{rec}.dat"
            if not (hea_path.exists() and dat_path.exists()):
                missing_records.append(rec)

    if missing_records:
        print(
            f"[download] Downloading {len(missing_records)}/{total_selected} missing "
            f"PTB healthy control records across {len(subjects)} subjects via wfdb.dl_files..."
        )
        batch_size = 15
        for start in range(0, len(missing_records), batch_size):
            batch = missing_records[start : start + batch_size]
            files = []
            for rec in batch:
                files.extend([f"{rec}.hea", f"{rec}.dat"])
            wfdb.dl_files("ptbdb", dl_dir=str(target_dir), files=files, keep_subdirs=True, overwrite=False)
            done = min(start + batch_size, len(missing_records))
            print(f"[download] PTB Progress: {done}/{len(missing_records)} records downloaded.")
    else:
        print(
            f"[download] All {total_selected} requested PTB records "
            f"({len(subjects)} subjects) already exist locally. Skipping download."
        )

    return target_dir


def parse_ecg_date_from_comments(comments: List[str]) -> Optional[datetime]:
    """Parse 'ECG date: DD.MM.YYYY' or similar date comment from WFDB header."""
    for line in comments:
        m = re.search(r"ECG date:\s*([0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{2,4})", line, re.IGNORECASE)
        if m:
            raw_date = m.group(1).replace("/", ".").replace("-", ".")
            for fmt in ("%d.%m.%Y", "%d.%m.%y", "%Y.%m.%d"):
                try:
                    return datetime.strptime(raw_date, fmt)
                except ValueError:
                    continue
    return None


def inspect_local_dataset(dataset_dir: Path, name: str) -> Dict[str, object]:
    """Read actual local WFDB headers and report verified dataset statistics."""
    hea_files = sorted(dataset_dir.rglob("*.hea"), key=lambda p: _natural_sort_key(str(p)))
    if not hea_files:
        print(f"[stats] No .hea files found under {dataset_dir}")
        return {}

    subjects: Dict[str, int] = {}
    subject_dates: Dict[str, set] = {}
    fs_set = set()
    durations_sec: List[float] = []
    n_signals_set = set()

    for hea_file in hea_files:
        rec_path = hea_file.with_suffix("")
        sub_name = hea_file.parent.name
        subjects[sub_name] = subjects.get(sub_name, 0) + 1
        try:
            hdr = wfdb.rdheader(str(rec_path))
            fs = float(hdr.fs)
            sig_len = int(hdr.sig_len)
            fs_set.add(fs)
            n_signals_set.add(int(hdr.n_sig))
            if fs > 0:
                durations_sec.append(sig_len / fs)
            dt = parse_ecg_date_from_comments(hdr.comments or [])
            if dt is not None:
                subject_dates.setdefault(sub_name, set()).add(dt.date())
        except Exception as exc:
            print(f"[stats] Warning reading {rec_path}: {exc}")

    rec_counts = list(subjects.values())
    multi_rec_subjects = sum(1 for c in rec_counts if c >= 2)
    multi_date_subjects = sum(1 for dates in subject_dates.values() if len(dates) >= 2)

    stats = {
        "dataset": name,
        "path": str(dataset_dir),
        "subjects": len(subjects),
        "recordings": len(hea_files),
        "multi_recording_subjects": multi_rec_subjects,
        "multi_date_subjects": multi_date_subjects,
        "sampling_rates_hz": sorted(fs_set),
        "signal_channels": sorted(n_signals_set),
        "recordings_per_subject_min": int(min(rec_counts)),
        "recordings_per_subject_median": float(np.median(rec_counts)),
        "recordings_per_subject_max": int(max(rec_counts)),
        "duration_sec_min": float(min(durations_sec)) if durations_sec else 0.0,
        "duration_sec_mean": float(np.mean(durations_sec)) if durations_sec else 0.0,
        "duration_sec_max": float(max(durations_sec)) if durations_sec else 0.0,
        "total_duration_min": float(sum(durations_sec) / 60.0) if durations_sec else 0.0,
    }

    print(f"\n=== Verified Local Dataset Statistics: {name} ===")
    print(f"  Directory                 : {stats['path']}")
    print(f"  Subjects                  : {stats['subjects']}")
    print(f"  Recordings                : {stats['recordings']}")
    print(f"  Subjects with >=2 recs    : {stats['multi_recording_subjects']}")
    print(f"  Subjects with >=2 dates   : {stats['multi_date_subjects']}")
    print(
        f"  Recordings / subject      : min={stats['recordings_per_subject_min']}, "
        f"median={stats['recordings_per_subject_median']:.1f}, max={stats['recordings_per_subject_max']}"
    )
    print(f"  Sampling rate(s) (Hz)     : {stats['sampling_rates_hz']}")
    print(f"  Channels per record       : {stats['signal_channels']}")
    print(
        f"  Recording duration (sec)  : min={stats['duration_sec_min']:.1f}, "
        f"mean={stats['duration_sec_mean']:.1f}, max={stats['duration_sec_max']:.1f}"
    )
    print(f"  Total recorded duration   : {stats['total_duration_min']:.2f} minutes\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PhysioNet ECG biometric datasets.")
    parser.add_argument(
        "--dataset",
        choices=["ecgiddb", "ptbdb", "all"],
        default="ecgiddb",
        help="Which PhysioNet dataset to download.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--stats-only", action="store_true", help="Skip download and inspect local files.")
    args = parser.parse_args()

    if args.dataset in ("ecgiddb", "all"):
        ecg_dir = args.raw_dir / "ecgiddb"
        if not args.stats_only:
            ecg_dir = download_ecgiddb(args.raw_dir, max_subjects=args.max_subjects)
        inspect_local_dataset(ecg_dir, "PhysioNet ECG-ID (ecgiddb)")

    if args.dataset in ("ptbdb", "all"):
        ptb_dir = args.raw_dir / "ptbdb"
        if not args.stats_only:
            ptb_dir = download_ptbdb_healthy(
                args.raw_dir,
                max_subjects=args.max_subjects if args.max_subjects is not None else 20,
            )
        inspect_local_dataset(ptb_dir, "PhysioNet PTB Healthy Controls (ptbdb)")


if __name__ == "__main__":
    main()
