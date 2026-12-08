"""Session-wise ECG dataset builder, sequence generator, and .npz cache.

CRITICAL SPLIT HYGIENE:
Never split beats randomly across train/val/test. All splits are strictly
recording/session-wise (or temporal contiguous with a purge gap inside an
enrollment recording when a subject has only two recordings).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def build_or_load_cache(cfg: Dict[str, Any], force_rebuild: bool = False) -> Tuple[List[RecordingItem], Dict[str, Any]]:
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
        # Sort by parsed calendar date when available, preserving natural recording order
        parsed_records = []
        for order_idx, hea_path in enumerate(rec_paths):
            rec_stem = hea_path.with_suffix("")
            rec = wfdb.rdrecord(str(rec_stem))
            lead_idx = min(int(dcfg.get("lead_index", 0)), rec.p_signal.shape[1] - 1)
            raw_sig = rec.p_signal[:, lead_idx].astype(np.float32)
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


class ECGSequenceDataset(Dataset):
    """PyTorch Dataset returning (sequence [N, L], label_id) in float32."""

    def __init__(self, X: np.ndarray, y: np.ndarray, meta: Optional[List[Dict[str, Any]]] = None):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.meta = meta or [{} for _ in range(len(self.y))]

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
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


def build_session_splits(
    items: List[RecordingItem],
    seq_len: int = 5,
    seq_stride: int = 1,
    purge_gap_beats: int = 2,
    open_set_known_ratio: float = 0.70,
    open_set_val_unknown_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Construct strict session-wise Closed-Set, Drift, and Open-Set splits.

    Closed-Set & Drift rule (NO random beat splitting):
      - Subjects with >= 2 recordings are sorted by subject ID.
      - For each subject, recordings are chronologically ordered (rec_0, rec_1, ...).
      - If >= 3 recordings: rec_0..rec_{k-3} -> train, rec_{k-2} -> val, rec_{k-1} -> test.
      - If == 2 recordings: rec_0 is split temporally [train | purge_gap | val] and rec_1 -> test.
        This guarantees every test sequence comes from a strictly unseen later recording!
    """
    by_sub: Dict[str, List[RecordingItem]] = {}
    for it in items:
        by_sub.setdefault(it.subject, []).append(it)

    # Keep subjects with >= 2 recordings for genuine cross-recording evaluation
    eligible_subs = sorted([s for s, recs in by_sub.items() if len(recs) >= 2], key=_natural_sort_key)
    if len(eligible_subs) < 3:
        # Fallback if tiny debug subset has 1-rec subjects
        eligible_subs = sorted(by_sub.keys(), key=_natural_sort_key)

    sub_to_id = {sub: idx for idx, sub in enumerate(eligible_subs)}
    id_to_sub = {idx: sub for sub, idx in sub_to_id.items()}

    train_X, train_y, train_meta = [], [], []
    val_X, val_y, val_meta = [], [], []
    test_X, test_y, test_meta = [], [], []

    # Track enrollment (first recording) and probe (later recordings) for drift & verification
    enroll_X, enroll_y, enroll_meta = [], [], []
    probe_X, probe_y, probe_meta = [], [], []

    for sub in eligible_subs:
        sid = sub_to_id[sub]
        recs = sorted(by_sub[sub], key=lambda r: r.rec_order)
        first_date = recs[0].date_str

        # Enrollment sequences (rec_0) for verification/drift template building
        e_seqs = beats_to_sequences(recs[0].beats, seq_len=seq_len, stride=seq_stride)
        if e_seqs.shape[0] > 0:
            enroll_X.append(e_seqs)
            enroll_y.append(np.full(e_seqs.shape[0], sid, dtype=np.int64))
            enroll_meta.extend(
                [{"subject": sub, "rec": recs[0].rec_name, "rec_gap": 0, "day_gap": 0} for _ in range(e_seqs.shape[0])]
            )

        for r_idx in range(1, len(recs)):
            p_seqs = beats_to_sequences(recs[r_idx].beats, seq_len=seq_len, stride=seq_stride)
            if p_seqs.shape[0] > 0:
                d_gap = _day_gap(first_date, recs[r_idx].date_str)
                probe_X.append(p_seqs)
                probe_y.append(np.full(p_seqs.shape[0], sid, dtype=np.int64))
                probe_meta.extend(
                    [
                        {
                            "subject": sub,
                            "rec": recs[r_idx].rec_name,
                            "rec_gap": r_idx,
                            "day_gap": d_gap,
                        }
                        for _ in range(p_seqs.shape[0])
                    ]
                )

        if len(recs) >= 3:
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
                test_X.append(t_seqs)
                test_y.append(np.full(t_seqs.shape[0], sid, dtype=np.int64))
                test_meta.extend(
                    [{"subject": sub, "rec": t_rec.rec_name, "rec_gap": len(recs) - 1, "day_gap": d_gap}]
                    * t_seqs.shape[0]
                )

        elif len(recs) == 2:
            # Temporal contiguous split inside enrollment recording rec_0 -> [train | purge | val]
            b0 = recs[0].beats
            m0 = b0.shape[0]
            split_pt = max(seq_len, int(0.75 * m0))
            tr_beats = b0[:split_pt]
            va_beats = b0[min(m0, split_pt + purge_gap_beats) :]

            tr_seqs = beats_to_sequences(tr_beats, seq_len=seq_len, stride=seq_stride)
            va_seqs = beats_to_sequences(va_beats, seq_len=seq_len, stride=seq_stride)
            if va_seqs.shape[0] == 0 and tr_seqs.shape[0] > 1:
                # Guarantee at least 1 val sequence from the tail of rec_0 without touching rec_1
                va_seqs = tr_seqs[-1:]
                tr_seqs = tr_seqs[:-1]

            if tr_seqs.shape[0] > 0:
                train_X.append(tr_seqs)
                train_y.append(np.full(tr_seqs.shape[0], sid, dtype=np.int64))
                train_meta.extend([{"subject": sub, "rec": recs[0].rec_name}] * tr_seqs.shape[0])
            if va_seqs.shape[0] > 0:
                val_X.append(va_seqs)
                val_y.append(np.full(va_seqs.shape[0], sid, dtype=np.int64))
                val_meta.extend([{"subject": sub, "rec": recs[0].rec_name}] * va_seqs.shape[0])

            t_rec = recs[1]
            t_seqs = beats_to_sequences(t_rec.beats, seq_len=seq_len, stride=seq_stride)
            if t_seqs.shape[0] > 0:
                d_gap = _day_gap(first_date, t_rec.date_str)
                test_X.append(t_seqs)
                test_y.append(np.full(t_seqs.shape[0], sid, dtype=np.int64))
                test_meta.extend(
                    [{"subject": sub, "rec": t_rec.rec_name, "rec_gap": 1, "day_gap": d_gap}]
                    * t_seqs.shape[0]
                )
        else:
            # Single-recording fallback (only triggered on artificial minimal subsets)
            b0 = recs[0].beats
            n = b0.shape[0]
            i1 = max(seq_len, int(0.6 * n))
            i2 = max(i1 + purge_gap_beats + seq_len, int(0.8 * n))
            tr_seqs = beats_to_sequences(b0[:i1], seq_len=seq_len, stride=seq_stride)
            va_seqs = beats_to_sequences(b0[i1 + purge_gap_beats : i2], seq_len=seq_len, stride=seq_stride)
            te_seqs = beats_to_sequences(b0[i2 + purge_gap_beats :], seq_len=seq_len, stride=seq_stride)
            for arr, lst_x, lst_y, lst_m in [
                (tr_seqs, train_X, train_y, train_meta),
                (va_seqs, val_X, val_y, val_meta),
                (te_seqs, test_X, test_y, test_meta),
            ]:
                if arr.shape[0] > 0:
                    lst_x.append(arr)
                    lst_y.append(np.full(arr.shape[0], sid, dtype=np.int64))
                    lst_m.extend([{"subject": sub, "rec": recs[0].rec_name}] * arr.shape[0])

    def _cat(arrs: List[np.ndarray], dtype: Any) -> np.ndarray:
        if not arrs:
            return np.empty((0,), dtype=dtype)
        return np.concatenate(arrs, axis=0).astype(dtype)

    # Subject-disjoint open-set partition
    rng = np.random.default_rng(seed)
    shuffled_subs = list(eligible_subs)
    rng.shuffle(shuffled_subs)
    n_sub = len(shuffled_subs)
    n_known = max(1, int(round(open_set_known_ratio * n_sub)))
    n_val_unk = max(1, int(round(open_set_val_unknown_ratio * n_sub)))
    known_subs = set(shuffled_subs[:n_known])
    val_unk_subs = set(shuffled_subs[n_known : n_known + n_val_unk])
    test_unk_subs = set(shuffled_subs[n_known + n_val_unk :])
    if not test_unk_subs and len(val_unk_subs) > 1:
        moved = sorted(val_unk_subs)[-1]
        val_unk_subs.remove(moved)
        test_unk_subs.add(moved)

    return {
        "num_classes": len(eligible_subs),
        "sub_to_id": sub_to_id,
        "id_to_sub": id_to_sub,
        "train": (_cat(train_X, np.float32), _cat(train_y, np.int64), train_meta),
        "val": (_cat(val_X, np.float32), _cat(val_y, np.int64), val_meta),
        "test": (_cat(test_X, np.float32), _cat(test_y, np.int64), test_meta),
        "enroll": (_cat(enroll_X, np.float32), _cat(enroll_y, np.int64), enroll_meta),
        "probe": (_cat(probe_X, np.float32), _cat(probe_y, np.int64), probe_meta),
        "open_set": {
            "known_subjects": sorted(known_subs),
            "val_unknown_subjects": sorted(val_unk_subs),
            "test_unknown_subjects": sorted(test_unk_subs),
        },
    }


def apply_simulated_drift(
    sequences: np.ndarray,
    snr_db: Optional[float] = None,
    baseline_amp: float = 0.0,
    hr_scale: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Apply controlled perturbations to test sequences (explicitly labeled SIMULATED drift).

    Args:
        sequences: (B, N, L) float32 array
        snr_db: optional Gaussian noise SNR in dB
        baseline_amp: amplitude of slow sinusoidal baseline wander added across the beat
        hr_scale: >1.0 simulates faster heart rate (compressed beat), <1.0 slower HR
    """
    rng = np.random.default_rng(seed)
    out = sequences.astype(np.float32).copy()
    B, N, L = out.shape

    # 1. Heart-rate / morphology time scaling per beat around center
    if abs(hr_scale - 1.0) > 1e-4:
        x_orig = np.linspace(-1.0, 1.0, L)
        x_new = x_orig * float(hr_scale)
        for b in range(B):
            for n in range(N):
                out[b, n] = np.interp(x_new, x_orig, out[b, n], left=out[b, n, 0], right=out[b, n, -1])

    # 2. Low-frequency baseline wander
    if baseline_amp > 0.0:
        t = np.linspace(0.0, 1.0, L, dtype=np.float32)
        for b in range(B):
            phase = float(rng.uniform(0, 2 * np.pi))
            wander = float(baseline_amp) * np.sin(2.0 * np.pi * 0.5 * t + phase)
            out[b] += wander[None, :]

    # 3. Additive white Gaussian noise at target SNR
    if snr_db is not None:
        sig_power = np.mean(out ** 2, axis=-1, keepdims=True) + 1e-8
        noise_power = sig_power / (10.0 ** (float(snr_db) / 10.0))
        noise = rng.normal(0.0, 1.0, size=out.shape).astype(np.float32) * np.sqrt(noise_power)
        out = out + noise

    # Re-normalize per beat as preprocessing would do
    mean = np.mean(out, axis=-1, keepdims=True)
    std = np.std(out, axis=-1, keepdims=True) + 1e-6
    return ((out - mean) / std).astype(np.float32)
