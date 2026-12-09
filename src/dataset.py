"""Session-wise ECG dataset builder, sequence generator, and .npz cache.

CRITICAL SPLIT HYGIENE (Zero Data Leakage):
- Never split beats randomly across train/val/test.
- Supports three strictly leak-free evaluation protocols:
  1) `closed_set`: Multi-recording subjects use earlier recordings for train,
     penultimate for val, and strictly unseen last recording `recs[-1]` for test & probe.
  2) `cross_session`: Enrol/train strictly on Session 1 (`recs[0]` split temporally
     with a purge gap into `[train | purge | val]`); ALL later sessions (`recs[1:]`)
     are 100% unseen and held out exclusively for test, verification, and drift probes.
  3) `open_set`: Subject-disjoint 70% known / 15% val-unknown / 15% test-unknown.
     Training & validation see ONLY `known_subjects`' `recs[0]`. `val_unknown`
     calibrates the rejection threshold; `test_unknown` and `known` `recs[1:]` are
     100% unseen until final evaluation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from src.preprocess import preprocess_recording


def _natural_sort_key(text: str) -> List[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def _parse_hea_date(comments: List[str]) -> Optional[str]:
    """Extract ISO date YYYY-MM-DD from WFDB header comments if present."""
    for line in comments:
        m = re.search(r"ECG date:\s*([0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{2,4})", line, re.IGNORECASE)
        if m:
            raw = m.group(1).replace("/", ".").replace("-", ".")
            for fmt in ("%d.%m.%Y", "%d.%m.%y", "%Y.%m.%d"):
                try:
                    return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
                except ValueError:
                    continue
    return None


@dataclass
class RecordingItem:
    subject: str
    rec_name: str
    rec_order: int
    date_str: str  # "" if unknown, else "YYYY-MM-DD"
    beats: np.ndarray  # float32 (N_beats, L)


def build_or_load_cache(
    cfg: Dict[str, Any], force_rebuild: bool = False
) -> Tuple[List[RecordingItem], Dict[str, Any]]:
    """Preprocess raw WFDB records once and cache float32 beats to .npz."""
    dcfg = cfg["data"]
    raw_dir = Path(dcfg["raw_dir"])
    proc_dir = Path(dcfg["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    target_fs = float(dcfg["target_fs"])
    before_ms = float(dcfg["beat_before_ms"])
    after_ms = float(dcfg["beat_after_ms"])
    beat_len = int(round((before_ms + after_ms) / 1000.0 * target_fs))
    max_sub = dcfg.get("max_subjects")
    tag = f"{dcfg['dataset']}_fs{int(target_fs)}_L{beat_len}_sub{max_sub or 'all'}"
    cache_path = proc_dir / f"{tag}.npz"

    if cache_path.exists() and not force_rebuild:
        data = np.load(cache_path, allow_pickle=False)
        all_beats = data["beats"].astype(np.float32)
        offsets = data["offsets"]
        subjects = data["subjects"]
        rec_names = data["rec_names"]
        rec_orders = data["rec_orders"]
        date_strs = data["date_strs"]
        items: List[RecordingItem] = []
        for i in range(len(subjects)):
            s_idx, e_idx = int(offsets[i, 0]), int(offsets[i, 1])
            items.append(
                RecordingItem(
                    subject=str(subjects[i]),
                    rec_name=str(rec_names[i]),
                    rec_order=int(rec_orders[i]),
                    date_str=str(date_strs[i]),
                    beats=all_beats[s_idx:e_idx],
                )
            )
        summary = {
            "cache_path": str(cache_path),
            "recordings": len(items),
            "subjects": len({it.subject for it in items}),
            "total_beats": int(all_beats.shape[0]),
            "beat_length": beat_len,
        }
        return items, summary

    hea_files = sorted(raw_dir.rglob("*.hea"), key=lambda p: _natural_sort_key(str(p)))
    if not hea_files:
        raise FileNotFoundError(
            f"No WFDB .hea files found in {raw_dir}. Run `python data/download.py` first."
        )

    by_subject: Dict[str, List[Path]] = {}
    for hea in hea_files:
        by_subject.setdefault(hea.parent.name, []).append(hea)

    subject_names = sorted(by_subject.keys(), key=_natural_sort_key)
    if max_sub is not None:
        subject_names = subject_names[: int(max_sub)]

    items = []
    beat_chunks: List[np.ndarray] = []
    offsets_list: List[List[int]] = []
    subjects_list: List[str] = []
    rec_names_list: List[str] = []
    rec_orders_list: List[int] = []
    date_strs_list: List[str] = []

    cursor = 0
    total_detected = 0
    total_kept = 0

    for sub in subject_names:
        import wfdb

        rec_paths = sorted(by_subject[sub], key=lambda p: _natural_sort_key(p.stem))
        parsed_records = []
        for order_idx, hea_path in enumerate(rec_paths):
            rec_stem = hea_path.with_suffix("")
            lead_idx = int(dcfg.get("lead_index", 0))
            rec = wfdb.rdrecord(str(rec_stem), channels=[lead_idx])
            raw_sig = rec.p_signal[:, 0].astype(np.float32)
            date_str = _parse_hea_date(rec.comments or []) or ""

            _, _, beats, qc = preprocess_recording(
                raw_sig,
                orig_fs=float(rec.fs),
                target_fs=target_fs,
                bandpass_low=float(dcfg["bandpass_low"]),
                bandpass_high=float(dcfg["bandpass_high"]),
                notch_freq=dcfg.get("notch_freq"),
                beat_before_ms=before_ms,
                beat_after_ms=after_ms,
            )
            total_detected += qc["detected_peaks"]
            total_kept += qc["kept_beats"]

            if beats.shape[0] == 0:
                continue
            parsed_records.append((date_str or "9999-99-99", order_idx, hea_path.stem, date_str, beats))

        parsed_records.sort(key=lambda x: (x[0], x[1]))
        for order_pos, (_, _, rec_name, date_str, beats) in enumerate(parsed_records):
            item = RecordingItem(
                subject=sub,
                rec_name=rec_name,
                rec_order=order_pos,
                date_str=date_str,
                beats=beats.astype(np.float32),
            )
            items.append(item)
            n_b = beats.shape[0]
            beat_chunks.append(beats.astype(np.float32))
            offsets_list.append([cursor, cursor + n_b])
            subjects_list.append(sub)
            rec_names_list.append(rec_name)
            rec_orders_list.append(order_pos)
            date_strs_list.append(date_str)
            cursor += n_b

    if not beat_chunks:
        raise RuntimeError("Preprocessing yielded 0 valid beats across all recordings.")

    all_beats = np.concatenate(beat_chunks, axis=0).astype(np.float32)
    np.savez_compressed(
        cache_path,
        beats=all_beats,
        offsets=np.asarray(offsets_list, dtype=np.int64),
        subjects=np.asarray(subjects_list),
        rec_names=np.asarray(rec_names_list),
        rec_orders=np.asarray(rec_orders_list, dtype=np.int64),
        date_strs=np.asarray(date_strs_list),
    )

    summary = {
        "cache_path": str(cache_path),
        "recordings": len(items),
        "subjects": len({it.subject for it in items}),
        "total_beats": int(all_beats.shape[0]),
        "total_detected_peaks": int(total_detected),
        "beat_length": beat_len,
        "qc_keep_rate": float(total_kept / max(1, total_detected)),
    }
    return items, summary


def beats_to_sequences(
    beats: np.ndarray,
    seq_len: int = 5,
    stride: int = 1,
    pad_short: bool = True,
) -> np.ndarray:
    """Convert consecutive beats (M, L) from ONE recording into sequences (K, seq_len, L)."""
    M, L = beats.shape
    if M == 0:
        return np.empty((0, seq_len, L), dtype=np.float32)
    if seq_len <= 1:
        return beats[:, None, :].astype(np.float32)

    if M < seq_len:
        if not pad_short:
            return np.empty((0, seq_len, L), dtype=np.float32)
        pad_count = seq_len - M
        pad = np.repeat(beats[-1:, :], pad_count, axis=0)
        seq = np.concatenate([beats, pad], axis=0)[None, :, :]
        return seq.astype(np.float32)

    seqs = [beats[i : i + seq_len] for i in range(0, M - seq_len + 1, max(1, stride))]
    return np.stack(seqs, axis=0).astype(np.float32)


def load_cohort_subjects(cohort_json_path: str | Path, cohort_split: str) -> List[str]:
    """Load disjoint tuning (20) or final (68) subjects from cohort JSON."""
    data = json.loads(Path(cohort_json_path).read_text(encoding="utf-8"))
    tuning = list(data.get("tuning_subjects", []))
    final = list(data.get("final_subjects", []))
    overlap = set(tuning) & set(final)
    if overlap:
        raise AssertionError(
            f"Cohort leakage detected in {cohort_json_path}: overlapping subjects {sorted(overlap)}"
        )
    split_key = cohort_split.strip().lower()
    if split_key == "tuning":
        return tuning
    if split_key == "final":
        return final
    raise ValueError(f"Unknown cohort_split '{cohort_split}'; expected 'tuning' or 'final'.")


def augment_ecg_sequence(
    seq: np.ndarray,
    rng: np.random.Generator,
    snr_range_db: Tuple[float, float] = (10.0, 30.0),
    hr_warp_range: Tuple[float, float] = (0.90, 1.10),
    amp_scale_range: Tuple[float, float] = (0.85, 1.15),
    wander_amp_range: Tuple[float, float] = (0.05, 0.35),
) -> np.ndarray:
    """Apply identical training-time perturbations to a sequence `(N, L)` for ALL models:
    1) +-10% time/heart-rate warp
    2) sinusoidal baseline wander
    3) additive Gaussian noise (SNR 10-30 dB)
    4) amplitude scaling + per-beat z-score normalization
    """
    out = np.asarray(seq, dtype=np.float32).copy()
    N, L = out.shape

    # 1. +/-10% heart-rate / time warp
    hr_scale = float(rng.uniform(hr_warp_range[0], hr_warp_range[1]))
    if abs(hr_scale - 1.0) > 1e-4:
        x_orig = np.linspace(-1.0, 1.0, L)
        x_new = x_orig * hr_scale
        for n in range(N):
            out[n] = np.interp(x_new, x_orig, out[n], left=out[n, 0], right=out[n, -1])

    # 2. Amplitude scaling
    gain = float(rng.uniform(amp_scale_range[0], amp_scale_range[1]))
    out *= gain

    # 3. Sinusoidal baseline wander
    t = np.linspace(0.0, 1.0, L, dtype=np.float32)
    w_amp = float(rng.uniform(wander_amp_range[0], wander_amp_range[1]))
    w_freq = float(rng.uniform(0.2, 0.8))
    w_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    wander = w_amp * np.sin(2.0 * np.pi * w_freq * t + w_phase)
    out += wander[None, :]

    # 4. Additive Gaussian noise (SNR 10-30 dB)
    snr_db = float(rng.uniform(snr_range_db[0], snr_range_db[1]))
    sig_power = float(np.mean(out**2)) + 1e-8
    noise_std = float(np.sqrt(sig_power / (10.0 ** (snr_db / 10.0))))
    noise = rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    out += noise

    # Per-beat z-score re-normalization (matches preprocessing output contract)
    mean = np.mean(out, axis=-1, keepdims=True)
    std = np.std(out, axis=-1, keepdims=True) + 1e-6
    return ((out - mean) / std).astype(np.float32)


class ECGSequenceDataset(Dataset):
    """PyTorch Dataset returning (sequence [N, L], label_id) in float32 with optional augmentation."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        meta: Optional[List[Dict[str, Any]]] = None,
        augment: bool = False,
        aug_prob: float = 0.85,
        aug_seed: int = 42,
    ):
        self.X_np = np.asarray(X, dtype=np.float32)
        self.X = torch.from_numpy(self.X_np)
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.meta = meta or [{} for _ in range(len(self.y))]
        self.augment = bool(augment)
        self.aug_prob = float(aug_prob)
        self._rng = np.random.default_rng(aug_seed)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.augment and float(self._rng.random()) < self.aug_prob:
            aug_seq = augment_ecg_sequence(self.X_np[idx], self._rng)
            return torch.from_numpy(aug_seq), self.y[idx]
        return self.X[idx], self.y[idx]


def make_balanced_sampler(y: np.ndarray) -> WeightedRandomSampler:
    """Create class-balanced WeightedRandomSampler for training."""
    classes, counts = np.unique(y, return_counts=True)
    weight_per_class = {int(c): 1.0 / float(cnt) for c, cnt in zip(classes, counts)}
    weights = np.asarray([weight_per_class[int(lbl)] for lbl in y], dtype=np.float64)
    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(y), replacement=True)


def _day_gap(date_a: str, date_b: str) -> Optional[int]:
    if not date_a or not date_b:
        return None
    try:
        da = datetime.strptime(date_a, "%Y-%m-%d")
        db = datetime.strptime(date_b, "%Y-%m-%d")
        return abs((db - da).days)
    except ValueError:
        return None


def _temporal_split_rec0(
    rec0: RecordingItem,
    seq_len: int,
    seq_stride: int,
    purge_gap_beats: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split a single enrollment recording chronologically into [train | purge | val]."""
    b0 = rec0.beats
    m0 = b0.shape[0]
    split_pt = max(seq_len, int(0.75 * m0))
    tr_beats = b0[:split_pt]
    va_beats = b0[min(m0, split_pt + purge_gap_beats) :]

    tr_seqs = beats_to_sequences(tr_beats, seq_len=seq_len, stride=seq_stride)
    va_seqs = beats_to_sequences(va_beats, seq_len=seq_len, stride=seq_stride)
    if va_seqs.shape[0] == 0 and tr_seqs.shape[0] > 1:
        va_seqs = tr_seqs[-1:]
        tr_seqs = tr_seqs[:-1]
    return tr_seqs, va_seqs


def build_session_splits(
    items: List[RecordingItem],
    seq_len: int = 5,
    seq_stride: int = 1,
    purge_gap_beats: int = 2,
    open_set_known_ratio: float = 0.70,
    open_set_val_unknown_ratio: float = 0.15,
    seed: int = 42,
    protocol: str = "cross_session",
    open_set_split_path: Optional[str | Path] = None,
    include_subjects: Optional[Sequence[str]] = None,
    enroll_recs: int = 1,
) -> Dict[str, Any]:
    """Construct strictly leak-free Closed-Set, Cross-Session, Dual-Enroll (Secondary), or Open-Set splits.

    Protocols:
      - `closed_set`: Multi-recording split (train=recs[:-2], val=recs[-2], test=recs[-1];
        for 2-rec subjects, train/val split rec_0 temporally and test=rec_1).
      - `cross_session` (default, primary): Enrol & train/val strictly on `recs[:enroll_recs]`
        (when enroll_recs=1: `rec_0` split `[train | purge | val]`, ALL `recs[1:]` unseen;
        secondary `enroll_recs=2` / `cross_session_2rec`: requires >=3 recordings, enrols on
        `rec_0 + rec_1`, trains/vals strictly from `recs[:2]`, tests strictly on unseen `recs[2:]`).
      - `open_set`: Disjoint subject split (known / val_unknown / test_unknown).
    """
    protocol = protocol.lower()
    if protocol == "cross_session_2rec":
        protocol = "cross_session"
        enroll_recs = 2
    if protocol not in ("closed_set", "cross_session", "open_set"):
        raise ValueError(
            f"Unsupported protocol '{protocol}'; choose closed_set, cross_session, cross_session_2rec, or open_set."
        )

    by_sub: Dict[str, List[RecordingItem]] = {}
    allowed_set = set(include_subjects) if include_subjects is not None else None
    for it in items:
        if allowed_set is not None and it.subject not in allowed_set:
            continue
        by_sub.setdefault(it.subject, []).append(it)

    min_recs_req = 3 if (protocol == "cross_session" and int(enroll_recs) >= 2) else 2
    eligible_subs = sorted(
        [s for s, recs in by_sub.items() if len(recs) >= min_recs_req], key=_natural_sort_key
    )
    if len(eligible_subs) < 3 and min_recs_req == 2:
        eligible_subs = sorted(by_sub.keys(), key=_natural_sort_key)

    open_set_fold: Optional[int] = None
    if open_set_split_path is not None:
        split_data = json.loads(Path(open_set_split_path).read_text(encoding="utf-8"))
        eligible_set = set(eligible_subs)
        known_subs = sorted(
            [s for s in split_data["known_subjects"] if s in eligible_set], key=_natural_sort_key
        )
        val_unk_subs = sorted(
            [s for s in split_data["val_unknown_subjects"] if s in eligible_set], key=_natural_sort_key
        )
        test_unk_subs = sorted(
            [s for s in split_data["test_unknown_subjects"] if s in eligible_set], key=_natural_sort_key
        )
        open_set_fold = split_data.get("fold")
    else:
        # Subject-disjoint open-set partition (deterministic by seed)
        rng = np.random.default_rng(seed)
        shuffled_subs = list(eligible_subs)
        rng.shuffle(shuffled_subs)
        n_sub = len(shuffled_subs)
        n_known = max(2, int(round(open_set_known_ratio * n_sub)))
        n_val_unk = max(1, int(round(open_set_val_unknown_ratio * n_sub)))
        if n_known + n_val_unk >= n_sub:
            n_known = max(1, n_sub - 2)
            n_val_unk = 1
        known_subs = sorted(shuffled_subs[:n_known], key=_natural_sort_key)
        val_unk_subs = sorted(shuffled_subs[n_known : n_known + n_val_unk], key=_natural_sort_key)
        test_unk_subs = sorted(shuffled_subs[n_known + n_val_unk :], key=_natural_sort_key)

    # In open_set protocol, ONLY known_subs are in the classifier label space!
    train_subs = known_subs if protocol == "open_set" else eligible_subs
    sub_to_id = {sub: idx for idx, sub in enumerate(train_subs)}
    id_to_sub = {idx: sub for sub, idx in sub_to_id.items()}

    train_X, train_y, train_meta = [], [], []
    val_X, val_y, val_meta = [], [], []
    test_X, test_y, test_meta = [], [], []
    enroll_X, enroll_y, enroll_meta = [], [], []
    probe_X, probe_y, probe_meta = [], [], []

    for sub in train_subs:
        sid = sub_to_id[sub]
        recs = sorted(by_sub[sub], key=lambda r: r.rec_order)
        first_date = recs[0].date_str

        # Enrollment sequences strictly from Session 1 (or Sessions 1+2 for secondary enroll_recs=2)
        enr_slice = recs[: max(1, int(enroll_recs))] if protocol == "cross_session" else recs[:1]
        for e_idx, e_rec in enumerate(enr_slice):
            e_seqs = beats_to_sequences(e_rec.beats, seq_len=seq_len, stride=seq_stride)
            if e_seqs.shape[0] > 0:
                enroll_X.append(e_seqs)
                enroll_y.append(np.full(e_seqs.shape[0], sid, dtype=np.int64))
                enroll_meta.extend(
                    [
                        {
                            "subject": sub,
                            "rec": e_rec.rec_name,
                            "rec_gap": e_idx,
                            "day_gap": _day_gap(first_date, e_rec.date_str),
                        }
                        for _ in range(e_seqs.shape[0])
                    ]
                )

        if protocol == "cross_session" and int(enroll_recs) >= 2 and len(recs) >= 3:
            # Secondary dual-recording enrollment protocol: train on rec_0 + head of rec_1,
            # val on tail of rec_1 after purge gap, test & probe strictly on unseen rec_2+.
            s0 = beats_to_sequences(recs[0].beats, seq_len=seq_len, stride=seq_stride)
            if s0.shape[0] > 0:
                train_X.append(s0)
                train_y.append(np.full(s0.shape[0], sid, dtype=np.int64))
                train_meta.extend([{"subject": sub, "rec": recs[0].rec_name}] * s0.shape[0])
            tr1, va1 = _temporal_split_rec0(recs[1], seq_len, seq_stride, purge_gap_beats)
            if tr1.shape[0] > 0:
                train_X.append(tr1)
                train_y.append(np.full(tr1.shape[0], sid, dtype=np.int64))
                train_meta.extend([{"subject": sub, "rec": recs[1].rec_name}] * tr1.shape[0])
            if va1.shape[0] > 0:
                val_X.append(va1)
                val_y.append(np.full(va1.shape[0], sid, dtype=np.int64))
                val_meta.extend([{"subject": sub, "rec": recs[1].rec_name}] * va1.shape[0])

            for r_idx in range(2, len(recs)):
                p_rec = recs[r_idx]
                p_seqs = beats_to_sequences(p_rec.beats, seq_len=seq_len, stride=seq_stride)
                if p_seqs.shape[0] > 0:
                    d_gap = _day_gap(first_date, p_rec.date_str)
                    meta_row = {"subject": sub, "rec": p_rec.rec_name, "rec_gap": r_idx, "day_gap": d_gap}
                    probe_X.append(p_seqs)
                    probe_y.append(np.full(p_seqs.shape[0], sid, dtype=np.int64))
                    probe_meta.extend([meta_row] * p_seqs.shape[0])
                    test_X.append(p_seqs)
                    test_y.append(np.full(p_seqs.shape[0], sid, dtype=np.int64))
                    test_meta.extend([meta_row] * p_seqs.shape[0])

        elif protocol == "closed_set" and len(recs) >= 3:
            # Multi-recording train/val, strictly unseen last recording for BOTH test and probe
            for rec in recs[:-2]:
                seqs = beats_to_sequences(rec.beats, seq_len=seq_len, stride=seq_stride)
                if seqs.shape[0] > 0:
                    train_X.append(seqs)
                    train_y.append(np.full(seqs.shape[0], sid, dtype=np.int64))
                    train_meta.extend([{"subject": sub, "rec": rec.rec_name}] * seqs.shape[0])

            v_seqs = beats_to_sequences(recs[-2].beats, seq_len=seq_len, stride=seq_stride)
            if v_seqs.shape[0] > 0:
                val_X.append(v_seqs)
                val_y.append(np.full(v_seqs.shape[0], sid, dtype=np.int64))
                val_meta.extend([{"subject": sub, "rec": recs[-2].rec_name}] * v_seqs.shape[0])

            t_rec = recs[-1]
            t_seqs = beats_to_sequences(t_rec.beats, seq_len=seq_len, stride=seq_stride)
            if t_seqs.shape[0] > 0:
                d_gap = _day_gap(first_date, t_rec.date_str)
                meta_row = {"subject": sub, "rec": t_rec.rec_name, "rec_gap": len(recs) - 1, "day_gap": d_gap}
                test_X.append(t_seqs)
                test_y.append(np.full(t_seqs.shape[0], sid, dtype=np.int64))
                test_meta.extend([meta_row] * t_seqs.shape[0])
                # Probe ONLY uses strictly unseen test recording (zero overlap with train/val!)
                probe_X.append(t_seqs)
                probe_y.append(np.full(t_seqs.shape[0], sid, dtype=np.int64))
                probe_meta.extend([meta_row] * t_seqs.shape[0])

        elif len(recs) >= 2:
            # cross_session / open_set / 2-rec closed_set:
            # Train & val strictly from recs[0]; ALL recs[1:] are 100% unseen test & probe!
            tr_seqs, va_seqs = _temporal_split_rec0(recs[0], seq_len, seq_stride, purge_gap_beats)
            if tr_seqs.shape[0] > 0:
                train_X.append(tr_seqs)
                train_y.append(np.full(tr_seqs.shape[0], sid, dtype=np.int64))
                train_meta.extend([{"subject": sub, "rec": recs[0].rec_name}] * tr_seqs.shape[0])
            if va_seqs.shape[0] > 0:
                val_X.append(va_seqs)
                val_y.append(np.full(va_seqs.shape[0], sid, dtype=np.int64))
                val_meta.extend([{"subject": sub, "rec": recs[0].rec_name}] * va_seqs.shape[0])

            for r_idx in range(1, len(recs)):
                p_rec = recs[r_idx]
                p_seqs = beats_to_sequences(p_rec.beats, seq_len=seq_len, stride=seq_stride)
                if p_seqs.shape[0] > 0:
                    d_gap = _day_gap(first_date, p_rec.date_str)
                    meta_row = {"subject": sub, "rec": p_rec.rec_name, "rec_gap": r_idx, "day_gap": d_gap}
                    probe_X.append(p_seqs)
                    probe_y.append(np.full(p_seqs.shape[0], sid, dtype=np.int64))
                    probe_meta.extend([meta_row] * p_seqs.shape[0])
                    if protocol in ("cross_session", "open_set") or r_idx == len(recs) - 1:
                        test_X.append(p_seqs)
                        test_y.append(np.full(p_seqs.shape[0], sid, dtype=np.int64))
                        test_meta.extend([meta_row] * p_seqs.shape[0])

    # Unknown-subject probe sequences (NEVER included in train or val!)
    def _gather_unknown_seqs(unk_subs: List[str]) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        u_X, u_y, u_meta = [], [], []
        for idx, sub in enumerate(unk_subs):
            for rec in sorted(by_sub[sub], key=lambda r: r.rec_order):
                seqs = beats_to_sequences(rec.beats, seq_len=seq_len, stride=seq_stride)
                if seqs.shape[0] > 0:
                    u_X.append(seqs)
                    u_y.append(np.full(seqs.shape[0], -(idx + 1), dtype=np.int64))
                    u_meta.extend([{"subject": sub, "rec": rec.rec_name}] * seqs.shape[0])
        if not u_X:
            return np.empty((0, seq_len, 1), dtype=np.float32), np.empty((0,), dtype=np.int64), []
        return np.concatenate(u_X, axis=0).astype(np.float32), np.concatenate(u_y, axis=0), u_meta

    def _cat(arrs: List[np.ndarray], dtype: Any) -> np.ndarray:
        if not arrs:
            return np.empty((0,), dtype=dtype)
        return np.concatenate(arrs, axis=0).astype(dtype)

    val_unk_X, val_unk_y, val_unk_meta = _gather_unknown_seqs(val_unk_subs)
    test_unk_X, test_unk_y, test_unk_meta = _gather_unknown_seqs(test_unk_subs)

    return {
        "protocol": protocol,
        "enroll_recs": int(enroll_recs),
        "num_classes": len(train_subs),
        "sub_to_id": sub_to_id,
        "id_to_sub": id_to_sub,
        "train": (_cat(train_X, np.float32), _cat(train_y, np.int64), train_meta),
        "val": (_cat(val_X, np.float32), _cat(val_y, np.int64), val_meta),
        "test": (_cat(test_X, np.float32), _cat(test_y, np.int64), test_meta),
        "enroll": (_cat(enroll_X, np.float32), _cat(enroll_y, np.int64), enroll_meta),
        "probe": (_cat(probe_X, np.float32), _cat(probe_y, np.int64), probe_meta),
        "open_set": {
            "fold": open_set_fold,
            "known_subjects": known_subs,
            "val_unknown_subjects": val_unk_subs,
            "test_unknown_subjects": test_unk_subs,
            "val_unknown": (val_unk_X, val_unk_y, val_unk_meta),
            "test_unknown": (test_unk_X, test_unk_y, test_unk_meta),
        },
    }


def apply_simulated_drift(
    sequences: np.ndarray,
    snr_db: Optional[float] = None,
    baseline_amp: float = 0.0,
    hr_scale: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Apply controlled perturbations to test sequences (explicitly labeled SIMULATED drift)."""
    rng = np.random.default_rng(seed)
    out = sequences.astype(np.float32).copy()
    B, N, L = out.shape

    if abs(hr_scale - 1.0) > 1e-4:
        x_orig = np.linspace(-1.0, 1.0, L)
        x_new = x_orig * float(hr_scale)
        for b in range(B):
            for n in range(N):
                out[b, n] = np.interp(x_new, x_orig, out[b, n], left=out[b, n, 0], right=out[b, n, -1])

    if baseline_amp > 0.0:
        t = np.linspace(0.0, 1.0, L, dtype=np.float32)
        for b in range(B):
            phase = float(rng.uniform(0, 2 * np.pi))
            wander = float(baseline_amp) * np.sin(2.0 * np.pi * 0.5 * t + phase)
            out[b] += wander[None, :]

    if snr_db is not None:
        sig_power = np.mean(out**2, axis=-1, keepdims=True) + 1e-8
        noise_power = sig_power / (10.0 ** (float(snr_db) / 10.0))
        noise = rng.normal(0.0, 1.0, size=out.shape).astype(np.float32) * np.sqrt(noise_power)
        out = out + noise

    mean = np.mean(out, axis=-1, keepdims=True)
    std = np.std(out, axis=-1, keepdims=True) + 1e-6
    return ((out - mean) / std).astype(np.float32)
