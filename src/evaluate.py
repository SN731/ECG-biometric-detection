"""Evaluation suite: identification (Rank-1/5), verification (EER/ROC/DET/FAR/FRR),
open-set protocol, session-gap & simulated drift, and CPU latency benchmarking.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from src.dataset import ECGSequenceDataset, apply_simulated_drift
from src.utils import count_parameters


def compute_eer_roc_det(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    max_curve_points: int = 120,
) -> Dict[str, Any]:
    """Compute Equal Error Rate (EER), AUROC, ROC, DET, and operating-point FAR/FRR.

    Higher scores indicate higher similarity (more likely genuine).
    """
    gen = np.asarray(genuine_scores, dtype=np.float64).ravel()
    imp = np.asarray(impostor_scores, dtype=np.float64).ravel()
    if gen.size == 0 or imp.size == 0:
        raise ValueError("Both genuine_scores and impostor_scores must be non-empty.")

    y_true = np.concatenate([np.ones(gen.size, dtype=np.int32), np.zeros(imp.size, dtype=np.int32)])
    y_score = np.concatenate([gen, imp])

    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    auroc = float(roc_auc_score(y_true, y_score))

    # Locate crossing where FPR == FNR via linear interpolation
    diff = fpr - fnr
    idx = int(np.argmin(np.abs(diff)))
    if diff[idx] == 0.0 or len(fpr) == 1:
        eer = float(0.5 * (fpr[idx] + fnr[idx]))
        eer_thresh = float(thresholds[idx])
    else:
        # Find sign change bracket around zero crossing
        crossings = np.where(np.sign(diff[:-1]) != np.sign(diff[1:]))[0]
        if crossings.size > 0:
            i0 = int(crossings[0])
            d0, d1 = diff[i0], diff[i0 + 1]
            alpha = abs(d0) / (abs(d0) + abs(d1) + 1e-12)
            eer = float(fpr[i0] + alpha * (fpr[i0 + 1] - fpr[i0]))
            t0 = thresholds[i0] if np.isfinite(thresholds[i0]) else thresholds[min(i0 + 1, len(thresholds) - 1)]
            t1 = thresholds[i0 + 1] if np.isfinite(thresholds[i0 + 1]) else t0
            eer_thresh = float(t0 + alpha * (t1 - t0))
        else:
            eer = float(0.5 * (fpr[idx] + fnr[idx]))
            eer_thresh = float(thresholds[idx])

    def _operating_point(target_far: float) -> Dict[str, float]:
        valid = np.where(fpr <= target_far)[0]
        if valid.size == 0:
            return {"threshold": float(thresholds[0]), "far": float(fpr[0]), "frr": float(fnr[0])}
        best_i = int(valid[-1])
        thr = float(thresholds[best_i]) if np.isfinite(thresholds[best_i]) else float(np.max(y_score) + 1e-6)
        return {"threshold": thr, "far": float(fpr[best_i]), "frr": float(fnr[best_i])}

    # Downsample curve points for compact JSON storage
    step = max(1, len(fpr) // max_curve_points)
    sel = np.unique(np.append(np.arange(0, len(fpr), step), len(fpr) - 1))

    return {
        "eer": float(eer),
        "eer_percent": float(eer * 100.0),
        "eer_threshold": float(eer_thresh),
        "auroc": float(auroc),
        "n_genuine": int(gen.size),
        "n_impostor": int(imp.size),
        "operating_points": {
            "at_eer": {
                "threshold": float(eer_thresh),
                "far": float(np.mean(imp >= eer_thresh)),
                "frr": float(np.mean(gen < eer_thresh)),
            },
            "at_far_1pct": _operating_point(0.01),
            "at_far_5pct": _operating_point(0.05),
        },
        "roc": {
            "fpr": [float(v) for v in fpr[sel]],
            "tpr": [float(v) for v in tpr[sel]],
        },
        "det": {
            "fpr": [float(v) for v in fpr[sel]],
            "fnr": [float(v) for v in fnr[sel]],
        },
    }


def compute_identification_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    id_to_sub: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Compute Rank-1, Rank-5, Macro-F1, per-subject accuracy, and confusion summary."""
    n = int(labels.shape[0])
    if n == 0:
        return {"rank1_acc": 0.0, "rank5_acc": 0.0, "macro_f1": 0.0, "n_samples": 0}

    preds = np.argmax(logits, axis=1)
    rank1 = float(np.mean(preds == labels))

    k = min(5, logits.shape[1])
    topk = np.argsort(-logits, axis=1)[:, :k]
    rank5 = float(np.mean([labels[i] in topk[i] for i in range(n)]))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))

    per_subject: Dict[str, float] = {}
    confusion_pairs: Dict[str, int] = {}
    for cls_id in np.unique(labels):
        mask = labels == cls_id
        name = id_to_sub.get(int(cls_id), str(cls_id)) if id_to_sub else str(cls_id)
        per_subject[name] = float(np.mean(preds[mask] == cls_id))
        wrong = preds[mask][preds[mask] != cls_id]
        for w in wrong:
            w_name = id_to_sub.get(int(w), str(w)) if id_to_sub else str(w)
            key = f"{name}->{w_name}"
            confusion_pairs[key] = confusion_pairs.get(key, 0) + 1

    top_confusions = sorted(confusion_pairs.items(), key=lambda kv: kv[1], reverse=True)[:10]
    sub_vals = list(per_subject.values())
    return {
        "n_samples": n,
        "rank1_acc": rank1,
        "rank1_percent": rank1 * 100.0,
        "rank5_acc": rank5,
        "rank5_percent": rank5 * 100.0,
        "macro_f1": macro_f1,
        "per_subject_acc": per_subject,
        "per_subject_summary": {
            "min": float(min(sub_vals)) if sub_vals else 0.0,
            "median": float(np.median(sub_vals)) if sub_vals else 0.0,
            "max": float(max(sub_vals)) if sub_vals else 0.0,
        },
        "top_confusions": [{"pair": k, "count": int(v)} for k, v in top_confusions],
    }


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Run CPU inference on `(X, y)` and return logits, embeddings, labels, sample attention."""
    model.eval()
    ds = ECGSequenceDataset(X, y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_logits, all_embs, all_labels = [], [], []
    sample_attn = None
    for xb, yb in loader:
        out = model(xb)
        all_logits.append(out["logits"].cpu().numpy())
        all_embs.append(out["embedding"].cpu().numpy())
        all_labels.append(yb.cpu().numpy())
        if sample_attn is None and out.get("attn_weights") is not None:
            sample_attn = out["attn_weights"][:8].cpu().numpy()

    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_embs, axis=0),
        np.concatenate(all_labels, axis=0),
        sample_attn,
    )


@torch.no_grad()
def measure_cpu_latency(
    model: nn.Module,
    seq_len: int,
    beat_len: int,
    warmup: int = 10,
    iters: int = 100,
) -> Dict[str, float]:
    """Measure real single-sequence inference latency on this laptop's CPU."""
    model.eval()
    dummy = torch.randn(1, seq_len, beat_len, dtype=torch.float32)
    for _ in range(warmup):
        _ = model(dummy)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(dummy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_seq = elapsed_ms / max(1, iters)
    return {
        "ms_per_sequence": float(ms_per_seq),
        "ms_per_beat": float(ms_per_seq / max(1, seq_len)),
        "seq_len": int(seq_len),
        "iters": int(iters),
    }


def build_subject_templates(embeddings: np.ndarray, labels: np.ndarray) -> Dict[int, np.ndarray]:
    """Average and L2-normalize enrollment embeddings per subject."""
    templates: Dict[int, np.ndarray] = {}
    for cls_id in np.unique(labels):
        embs = embeddings[labels == cls_id]
        mean_emb = np.mean(embs, axis=0)
        norm = float(np.linalg.norm(mean_emb)) + 1e-8
        templates[int(cls_id)] = (mean_emb / norm).astype(np.float32)
    return templates


def compute_verification_scores(
    templates: Dict[int, np.ndarray],
    probe_embs: np.ndarray,
    probe_labels: np.ndarray,
    impostor_embs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute genuine vs impostor cosine similarity scores against enrolled templates."""
    if not templates or probe_embs.shape[0] == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    t_ids = sorted(templates.keys())
    t_mat = np.stack([templates[k] for k in t_ids], axis=0)  # (K, D)
    id_to_col = {sid: idx for idx, sid in enumerate(t_ids)}

    sims = probe_embs @ t_mat.T  # Cosine similarity since both are L2-normalized
    genuine: List[float] = []
    impostor: List[float] = []

    for i, lbl in enumerate(probe_labels):
        col = id_to_col.get(int(lbl))
        if col is not None:
            genuine.append(float(sims[i, col]))
            # Other enrolled users serve as closed-set impostor trials
            other_cols = [c for c in range(len(t_ids)) if c != col]
            if other_cols:
                impostor.extend(sims[i, other_cols].tolist())

    if impostor_embs is not None and impostor_embs.shape[0] > 0:
        unk_sims = impostor_embs @ t_mat.T
        # Max similarity across enrolled templates (hardest open-set impostor score)
        impostor.extend(np.max(unk_sims, axis=1).tolist())

    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def evaluate_full_run(
    model: nn.Module,
    splits: Dict[str, Any],
    cfg: Dict[str, Any],
    checkpoint_path: Optional[Path] = None,
    epoch_times_sec: Optional[List[float]] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run complete evaluation: closed-set, open-set verification, real & simulated drift."""
    id_to_sub = splits["id_to_sub"]
    sub_to_id = splits["sub_to_id"]
    X_test, y_test, test_meta = splits["test"]
    X_enr, y_enr, _ = splits["enroll"]
    X_prb, y_prb, prb_meta = splits["probe"]

    batch_size = int(cfg["train"]["batch_size"])
    seq_len = int(X_test.shape[1]) if X_test.size else int(cfg["data"]["seq_len"])
    beat_len = int(X_test.shape[2]) if X_test.size else 180

    # 1. Closed-set identification on held-out later recordings
    test_logits, test_embs, test_labels, sample_attn = predict_dataset(model, X_test, y_test, batch_size)
    closed_set_metrics = compute_identification_metrics(test_logits, test_labels, id_to_sub)

    # 2. Enrollment vs Probe verification + Open-set impostor rejection
    _, enr_embs, enr_labels, _ = predict_dataset(model, X_enr, y_enr, batch_size)
    prb_logits, prb_embs, prb_labels, _ = predict_dataset(model, X_prb, y_prb, batch_size)

    known_subs = set(splits["open_set"]["known_subjects"])
    unk_subs = set(splits["open_set"]["test_unknown_subjects"])
    known_ids = {sub_to_id[s] for s in known_subs if s in sub_to_id}
    unk_ids = {sub_to_id[s] for s in unk_subs if s in sub_to_id}

    all_templates = build_subject_templates(enr_embs, enr_labels)
    gen_all, imp_all = compute_verification_scores(all_templates, prb_embs, prb_labels)
    verif_metrics = compute_eer_roc_det(gen_all, imp_all)

    # Open-set verification (enrolled = known_ids, impostors = unseen unk_ids)
    known_templates = {k: v for k, v in all_templates.items() if k in known_ids}
    known_prb_mask = np.isin(prb_labels, list(known_ids))
    unk_prb_mask = np.isin(prb_labels, list(unk_ids))
    open_set_metrics: Dict[str, Any] = {}
    if known_templates and np.any(known_prb_mask) and np.any(unk_prb_mask):
        gen_os, imp_os = compute_verification_scores(
            known_templates,
            prb_embs[known_prb_mask],
            prb_labels[known_prb_mask],
            impostor_embs=prb_embs[unk_prb_mask],
        )
        open_set_metrics = compute_eer_roc_det(gen_os, imp_os)
    else:
        open_set_metrics = {"note": "Insufficient open-set subjects in subset", "eer_percent": None}

    # 3. Real session-gap drift (from actual recording gap & header date gap)
    real_drift: Dict[str, Any] = {}
    rec_gaps = np.asarray([m.get("rec_gap", 1) for m in prb_meta], dtype=np.int64)
    day_gaps = [m.get("day_gap") for m in prb_meta]

    for label, mask in [
        ("session_gap_1", rec_gaps == 1),
        ("session_gap_2plus", rec_gaps >= 2),
        ("same_day_recordings", np.asarray([d == 0 for d in day_gaps], dtype=bool)),
        ("multi_day_recordings", np.asarray([d is not None and d >= 1 for d in day_gaps], dtype=bool)),
    ]:
        if np.any(mask):
            m_id = compute_identification_metrics(prb_logits[mask], prb_labels[mask], id_to_sub)
            g_s, i_s = compute_verification_scores(all_templates, prb_embs[mask], prb_labels[mask])
            eer_val = compute_eer_roc_det(g_s, i_s)["eer_percent"] if g_s.size and i_s.size else None
            real_drift[label] = {
                "simulated": False,
                "n_samples": int(np.sum(mask)),
                "rank1_percent": m_id["rank1_percent"],
                "eer_percent": eer_val,
            }

    # 4. Controlled perturbation drift (explicitly marked SIMULATED)
    ecfg = cfg.get("eval", {})
    sim_drift: Dict[str, Any] = {}
    for snr in ecfg.get("drift_snr_levels", [20.0, 15.0, 10.0]):
        X_noisy = apply_simulated_drift(X_test, snr_db=float(snr), seed=int(cfg["seed"]))
        n_logits, n_embs, n_labels, _ = predict_dataset(model, X_noisy, y_test, batch_size)
        m_id = compute_identification_metrics(n_logits, n_labels, id_to_sub)
        g_s, i_s = compute_verification_scores(all_templates, n_embs, n_labels)
        eer_val = compute_eer_roc_det(g_s, i_s)["eer_percent"] if g_s.size and i_s.size else None
        sim_drift[f"awgn_snr_{int(snr)}dB"] = {
            "simulated": True,
            "rank1_percent": m_id["rank1_percent"],
            "eer_percent": eer_val,
        }

    wander_amp = float(ecfg.get("drift_baseline_amp", 0.35))
    X_wander = apply_simulated_drift(X_test, baseline_amp=wander_amp, seed=int(cfg["seed"]))
    w_logits, w_embs, w_labels, _ = predict_dataset(model, X_wander, y_test, batch_size)
    g_w, i_w = compute_verification_scores(all_templates, w_embs, w_labels)
    sim_drift["baseline_wander"] = {
        "simulated": True,
        "amplitude": wander_amp,
        "rank1_percent": compute_identification_metrics(w_logits, w_labels, id_to_sub)["rank1_percent"],
        "eer_percent": compute_eer_roc_det(g_w, i_w)["eer_percent"] if g_w.size and i_w.size else None,
    }

    for hr_s in ecfg.get("drift_hr_scales", [0.9, 1.1]):
        X_hr = apply_simulated_drift(X_test, hr_scale=float(hr_s), seed=int(cfg["seed"]))
        h_logits, h_embs, h_labels, _ = predict_dataset(model, X_hr, y_test, batch_size)
        g_h, i_h = compute_verification_scores(all_templates, h_embs, h_labels)
        sim_drift[f"hr_scale_{hr_s:.1f}"] = {
            "simulated": True,
            "hr_scale": float(hr_s),
            "rank1_percent": compute_identification_metrics(h_logits, h_labels, id_to_sub)["rank1_percent"],
            "eer_percent": compute_eer_roc_det(g_h, i_h)["eer_percent"] if g_h.size and i_h.size else None,
        }

    # 5. Model footprint & CPU latency
    params = count_parameters(model)
    ckpt_mb = float(checkpoint_path.stat().st_size / (1024 * 1024)) if checkpoint_path and checkpoint_path.exists() else None
    latency = measure_cpu_latency(
        model,
        seq_len=seq_len,
        beat_len=beat_len,
        warmup=int(ecfg.get("latency_warmup", 10)),
        iters=int(ecfg.get("latency_iters", 100)),
    )

    results = {
        "model_name": cfg["model"]["name"],
        "config": cfg,
        "num_classes": int(splits["num_classes"]),
        "params": params,
        "checkpoint_size_mb": ckpt_mb,
        "cpu_latency": latency,
        "mean_epoch_time_sec": float(np.mean(epoch_times_sec)) if epoch_times_sec else None,
        "closed_set": closed_set_metrics,
        "verification": verif_metrics,
        "open_set": open_set_metrics,
        "drift": {
            "real_sessions": real_drift,
            "simulated_perturbations": sim_drift,
        },
    }

    viz_artifacts = {
        "test_embeddings": test_embs.astype(np.float32),
        "test_labels": test_labels.astype(np.int64),
        "sample_sequences": X_test[:8].astype(np.float32),
    }
    if sample_attn is not None:
        viz_artifacts["sample_attn"] = sample_attn.astype(np.float32)

    return results, viz_artifacts
