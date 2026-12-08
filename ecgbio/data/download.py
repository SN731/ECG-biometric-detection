"""Automated PhysioNet dataset download utilities."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import wfdb

logger = logging.getLogger(__name__)


def download_ecg_id(
    raw_dir: Path,
    max_subjects: int | None = None,
    max_records_per_subject: int | None = None,
) -> Path:
    """Download PhysioNet ECG-ID (`ecgiddb`) records into `raw_dir / 'ecg_id'`."""
    target_dir = raw_dir / "ecg_id"
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Fetching ECG-ID record index from PhysioNet...")
    all_records: list[str] = wfdb.get_record_list("ecgiddb")
    by_subject: dict[str, list[str]] = {}
    for rec in all_records:
        parts = rec.split("/")
        if len(parts) == 2:
            sub, _ = parts
            by_subject.setdefault(sub, []).append(rec)

    subjects = sorted(by_subject.keys())
    if max_subjects is not None:
        subjects = subjects[:max_subjects]

    selected_records: list[str] = []
    for sub in subjects:
        recs = sorted(by_subject[sub])
        if max_records_per_subject is not None:
            recs = recs[:max_records_per_subject]
        for rec in recs:
            local_hea = target_dir / f"{rec}.hea"
            local_dat = target_dir / f"{rec}.dat"
            if not (local_hea.exists() and local_dat.exists()):
                selected_records.append(rec)

    if selected_records:
        logger.info(
            "Downloading %d ECG-ID records for %d subjects...", len(selected_records), len(subjects)
        )
        wfdb.dl_database("ecgiddb", dl_dir=str(target_dir), records=selected_records)
    else:
        logger.info("All requested ECG-ID records (%d subjects) already cached.", len(subjects))

    return target_dir


def _fetch_ptb_healthy_controls_index() -> list[str]:
    """Download PTB `CONTROLS` file or fallback to scanning headers."""
    controls_url = "https://physionet.org/files/ptbdb/1.0.0/CONTROLS"
    try:
        with urllib.request.urlopen(controls_url, timeout=20) as resp:
            lines = resp.read().decode("utf-8", errors="ignore").splitlines()
        return [line.strip() for line in lines if line.strip()]
    except Exception as exc:
        logger.warning("Could not fetch PTB CONTROLS list (%s); using record list.", exc)
        return []


def download_ptb_healthy(
    raw_dir: Path,
    max_subjects: int | None = 20,
    multi_session_only: bool = True,
) -> Path:
    """Download PhysioNet PTB Diagnostic ECG healthy control records into `raw_dir / 'ptb'`."""
    target_dir = raw_dir / "ptb"
    target_dir.mkdir(parents=True, exist_ok=True)

    controls = _fetch_ptb_healthy_controls_index()
    if not controls:
        controls = [r for r in wfdb.get_record_list("ptbdb") if r.startswith("patient")]

    by_patient: dict[str, list[str]] = {}
    for rec in controls:
        parts = rec.split("/")
        if len(parts) == 2:
            by_patient.setdefault(parts[0], []).append(rec)

    patients = sorted(by_patient.keys())
    if multi_session_only:
        patients = [p for p in patients if len(by_patient[p]) >= 2]
    if max_subjects is not None:
        patients = patients[:max_subjects]

    to_download: list[str] = []
    for pat in patients:
        for rec in by_patient[pat]:
            if not ((target_dir / f"{rec}.hea").exists() and (target_dir / f"{rec}.dat").exists()):
                to_download.append(rec)

    if to_download:
        logger.info(
            "Downloading %d PTB healthy control records (%d patients)...",
            len(to_download),
            len(patients),
        )
        wfdb.dl_database("ptbdb", dl_dir=str(target_dir), records=to_download)
    else:
        logger.info("Requested PTB records (%d patients) already cached.", len(patients))

    return target_dir
