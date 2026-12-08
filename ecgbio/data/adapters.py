"""Dataset adapters for PhysioNet ECG biometric and clinical databases."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import wfdb

logger = logging.getLogger(__name__)

_DATE_PATTERNS = (
    re.compile(r"(?:ECG\s*date|Date)\s*[:=]\s*(\d{2}[./-]\d{2}[./-]\d{2,4})", re.IGNORECASE),
    re.compile(r"(\d{4}-\d{2}-\d{2})"),
)


@dataclass(frozen=True)
class SessionRecord:
    """Metadata describing a single ECG recording assigned to a subject and session."""

    dataset: str
    subject_id: str
    session_id: str
    record_name: str
    record_path: Path
    fs: int
    lead_index: int
    recording_date: str | None = None
    comments: list[str] = field(default_factory=list)


def _extract_date_from_header(header: wfdb.Record) -> str | None:
    if getattr(header, "base_date", None):
        return str(header.base_date)
    for comment in getattr(header, "comments", None) or []:
        for pat in _DATE_PATTERNS:
            match = pat.search(str(comment))
            if match:
                return match.group(1)
    return None


def _session_label(index: int) -> str:
    """Convert 0-based session index into session_A, session_B, ..."""
    if index < 26:
        return f"session_{chr(ord('A') + index)}"
    return f"session_{index}"


class BaseDatasetAdapter(ABC):
    """Abstract adapter interface for multi-session / biometric ECG datasets."""

    dataset_name: str

    @abstractmethod
    def discover_records(
        self,
        raw_dir: Path,
        session_definition: Literal["recording_index", "date_from_header"] = "recording_index",
        lead_index: int = 0,
    ) -> list[SessionRecord]:
        """Discover recordings and assign subject/session identifiers."""

    def load_signal(self, record: SessionRecord) -> tuple[np.ndarray, int]:
        """Read 1D signal for `record.lead_index` and native sampling frequency."""
        sig, fields = wfdb.rdsamp(str(record.record_path))
        if sig.ndim == 1:
            lead_sig = sig.astype(np.float64)
        else:
            if record.lead_index >= sig.shape[1]:
                raise ValueError(
                    f"Requested lead_index={record.lead_index} but {record.record_path} "
                    f"only has {sig.shape[1]} channels"
                )
            lead_sig = sig[:, record.lead_index].astype(np.float64)
        fs = int(fields["fs"])
        return lead_sig, fs


class ECGIDAdapter(BaseDatasetAdapter):
    """Adapter for the PhysioNet ECG-ID database (`ecgiddb`)."""

    dataset_name = "ecg_id"

    def discover_records(
        self,
        raw_dir: Path,
        session_definition: Literal["recording_index", "date_from_header"] = "recording_index",
        lead_index: int = 0,
    ) -> list[SessionRecord]:
        base = raw_dir / "ecg_id"
        if not base.exists():
            return []

        records: list[SessionRecord] = []
        subject_dirs = sorted(
            [p for p in base.iterdir() if p.is_dir() and p.name.startswith("Person_")]
        )
        for sub_dir in subject_dirs:
            hea_files = sorted(
                sub_dir.rglob("*.hea"),
                key=lambda p: self._rec_sort_key(p.stem),
            )
            if not hea_files:
                continue

            parsed: list[tuple[Path, wfdb.Record, str | None]] = []
            for hea in hea_files:
                rec_path = hea.with_suffix("")
                try:
                    header = wfdb.rdheader(str(rec_path))
                except Exception as exc:
                    logger.warning("Failed to read header %s: %s", rec_path, exc)
                    continue
                rec_date = _extract_date_from_header(header)
                parsed.append((rec_path, header, rec_date))

            if not parsed:
                continue

            if session_definition == "recording_index":
                for idx, (rec_path, header, rec_date) in enumerate(parsed):
                    records.append(
                        SessionRecord(
                            dataset=self.dataset_name,
                            subject_id=sub_dir.name,
                            session_id=_session_label(idx),
                            record_name=rec_path.name,
                            record_path=rec_path,
                            fs=int(header.fs),
                            lead_index=lead_index,
                            recording_date=rec_date,
                            comments=[str(c) for c in (header.comments or [])],
                        )
                    )
            else:
                date_to_session: dict[str, str] = {}
                for rec_path, header, rec_date in parsed:
                    if rec_date is None:
                        continue
                    if rec_date not in date_to_session:
                        date_to_session[rec_date] = _session_label(len(date_to_session))
                    records.append(
                        SessionRecord(
                            dataset=self.dataset_name,
                            subject_id=sub_dir.name,
                            session_id=date_to_session[rec_date],
                            record_name=rec_path.name,
                            record_path=rec_path,
                            fs=int(header.fs),
                            lead_index=lead_index,
                            recording_date=rec_date,
                            comments=[str(c) for c in (header.comments or [])],
                        )
                    )
        return records

    @staticmethod
    def _rec_sort_key(stem: str) -> tuple[int, str]:
        match = re.search(r"(\d+)$", stem)
        return (int(match.group(1)) if match else 0, stem)


class PTBAdapter(BaseDatasetAdapter):
    """Adapter for PhysioNet PTB Diagnostic ECG (`ptbdb`), filtering healthy controls."""

    dataset_name = "ptb"

    def __init__(self, healthy_only: bool = True) -> None:
        self.healthy_only = healthy_only

    def discover_records(
        self,
        raw_dir: Path,
        session_definition: Literal["recording_index", "date_from_header"] = "recording_index",
        lead_index: int = 0,
    ) -> list[SessionRecord]:
        base = raw_dir / "ptb"
        if not base.exists():
            return []

        records: list[SessionRecord] = []
        patient_dirs = sorted(
            [p for p in base.iterdir() if p.is_dir() and p.name.startswith("patient")]
        )
        for pat_dir in patient_dirs:
            hea_files = sorted(pat_dir.rglob("*.hea"))
            parsed: list[tuple[Path, wfdb.Record, str | None]] = []
            for hea in hea_files:
                rec_path = hea.with_suffix("")
                try:
                    header = wfdb.rdheader(str(rec_path))
                except Exception as exc:
                    logger.warning("Failed to read PTB header %s: %s", rec_path, exc)
                    continue
                comments_text = " ".join(str(c) for c in (header.comments or []))
                if self.healthy_only and "healthy control" not in comments_text.lower():
                    continue
                rec_date = _extract_date_from_header(header)
                parsed.append((rec_path, header, rec_date))

            if not parsed:
                continue

            if session_definition == "date_from_header":
                date_map: dict[str, str] = {}
                for rec_path, header, rec_date in parsed:
                    key = rec_date or rec_path.stem
                    if key not in date_map:
                        date_map[key] = _session_label(len(date_map))
                    records.append(
                        SessionRecord(
                            dataset=self.dataset_name,
                            subject_id=pat_dir.name,
                            session_id=date_map[key],
                            record_name=rec_path.name,
                            record_path=rec_path,
                            fs=int(header.fs),
                            lead_index=lead_index,
                            recording_date=rec_date,
                            comments=[str(c) for c in (header.comments or [])],
                        )
                    )
            else:
                for idx, (rec_path, header, rec_date) in enumerate(parsed):
                    records.append(
                        SessionRecord(
                            dataset=self.dataset_name,
                            subject_id=pat_dir.name,
                            session_id=_session_label(idx),
                            record_name=rec_path.name,
                            record_path=rec_path,
                            fs=int(header.fs),
                            lead_index=lead_index,
                            recording_date=rec_date,
                            comments=[str(c) for c in (header.comments or [])],
                        )
                    )
        return records


class MITDBNSRAdapter(BaseDatasetAdapter):
    """Adapter for PhysioNet MIT-BIH Normal Sinus Rhythm (`nsrdb`) single-session baseline."""

    dataset_name = "mitdb_nsr"

    def discover_records(
        self,
        raw_dir: Path,
        session_definition: Literal["recording_index", "date_from_header"] = "recording_index",
        lead_index: int = 0,
    ) -> list[SessionRecord]:
        base = raw_dir / "mitdb_nsr"
        if not base.exists():
            return []

        records: list[SessionRecord] = []
        for hea in sorted(base.rglob("*.hea")):
            rec_path = hea.with_suffix("")
            try:
                header = wfdb.rdheader(str(rec_path))
            except Exception as exc:
                logger.warning("Failed to read NSRDB header %s: %s", rec_path, exc)
                continue
            records.append(
                SessionRecord(
                    dataset=self.dataset_name,
                    subject_id=f"nsr_{rec_path.stem}",
                    session_id="session_A",
                    record_name=rec_path.name,
                    record_path=rec_path,
                    fs=int(header.fs),
                    lead_index=lead_index,
                    recording_date=_extract_date_from_header(header),
                    comments=[str(c) for c in (header.comments or [])],
                )
            )
        return records


def get_adapter(dataset_name: str) -> BaseDatasetAdapter:
    """Factory returning the dataset adapter for `dataset_name`."""
    adapters: dict[str, BaseDatasetAdapter] = {
        "ecg_id": ECGIDAdapter(),
        "ptb": PTBAdapter(healthy_only=True),
        "mitdb_nsr": MITDBNSRAdapter(),
    }
    if dataset_name not in adapters:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Valid options: {sorted(adapters)}")
    return adapters[dataset_name]
