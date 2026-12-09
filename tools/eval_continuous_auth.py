"""Quantified Continuous Authentication & Intruder-Takeover Benchmark (Part B).

Strict zero-leakage protocol (Phase A.1):
  - Subjects with >= 3 recordings (`rec_0`, `rec_1`, `rec_2+`) are selected.
  - `rec_0`: Enrollment only (builds enrolled template).
  - `rec_1`: Threshold calibration ONLY (computes genuine vs cross-subject impostor
    cosine similarities on `rec_1` to select EER operating threshold `tau_cal`).
  - `rec_2+`: Strictly unseen evaluation ONLY (genuine stream stability + paired
    intruder takeover test using `rec_2+` streams).
  - Evaluates across >= 3 seed checkpoints and reports mean +/- SD across seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import wfdb

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.continuous_auth import ContinuousAuthenticator
from src.dataset import _natural_sort_key, beats_to_sequences
from src.evaluate import compute_eer_roc_det
from src.models import build_model
from src.preprocess import preprocess_recording
from src.stats import subject_cluster_bootstrap_ci
from src.utils import configure_cpu


def _summary_stats(vals: List[float]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "median": None, "p95": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def load_multi_visit_subjects(raw_dir: Path, max_subjects: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load subjects with >= 3 recordings (`rec_0` enroll, `rec_1` calibrate, `rec_2+` test)."""
    by_sub: Dict[str, List[Path]] = {}
    for hea in sorted(raw_dir.rglob("*.hea"), key=lambda p: _natural_sort_key(str(p))):
        by_sub.setdefault(hea.parent.name, []).append(hea)

    subjects_data = []
    for sub in sorted(by_sub.keys(), key=_natural_sort_key):
        recs = sorted(by_sub[sub], key=lambda p: _natural_sort_key(p.stem))
        if len(recs) < 3:
            continue
        rec_signals = []
        fs_val = 500.0
        for rec_hea in recs:
            rec = wfdb.rdrecord(str(rec_hea.with_suffix("")), channels=[0])
            fs_val = float(rec.fs)
            rec_signals.append(rec.p_signal[:, 0].astype(np.float32))

        subjects_data.append(
            {
                "subject": sub,
                "fs": fs_val,
                "enroll_sig": rec_signals[0],  # rec_0
                "calib_sig": rec_signals[1],  # rec_1
                "test_sigs": rec_signals[2:],  # rec_2+
            }
        )
        if max_subjects is not None and len(subjects_data) >= max_subjects:
            break
    return subjects_data


@torch.no_grad()
def calibrate_threshold_on_rec1(
    model: torch.nn.Module,
    subjects_data: List[Dict[str, Any]],
    dcfg: Dict[str, Any],
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Build templates from `rec_0` and calibrate EER threshold strictly on `rec_1`."""
    seq_len = int(dcfg["seq_len"])
    target_fs = float(dcfg["target_fs"])
    bp_low = float(dcfg["bandpass_low"])
    bp_high = float(dcfg["bandpass_high"])
    notch = dcfg.get("notch_freq")
    b_ms = float(dcfg["beat_before_ms"])
    a_ms = float(dcfg["beat_after_ms"])

    templates: Dict[str, np.ndarray] = {}
    calib_embs: Dict[str, np.ndarray] = {}

    for item in subjects_data:
        sub = item["subject"]
        _, _, enr_beats, _ = preprocess_recording(
            item["enroll_sig"], item["fs"], target_fs, bp_low, bp_high, notch, b_ms, a_ms
        )
        _, _, cal_beats, _ = preprocess_recording(
            item["calib_sig"], item["fs"], target_fs, bp_low, bp_high, notch, b_ms, a_ms
        )
        if enr_beats.shape[0] == 0 or cal_beats.shape[0] == 0:
            continue

        enr_seqs = beats_to_sequences(enr_beats, seq_len=seq_len, stride=1, pad_short=True)
        cal_seqs = beats_to_sequences(cal_beats, seq_len=seq_len, stride=1, pad_short=True)

        e_out = model(torch.from_numpy(enr_seqs))["embedding"].cpu().numpy()
        mean_e = np.mean(e_out, axis=0)
        templates[sub] = (mean_e / (float(np.linalg.norm(mean_e)) + 1e-8)).astype(np.float32)
        calib_embs[sub] = model(torch.from_numpy(cal_seqs))["embedding"].cpu().numpy()

    valid_subs = sorted(templates.keys())
    if len(valid_subs) < 2:
        raise RuntimeError("Need >= 2 subjects with valid rec_0 and rec_1 for calibration.")

    t_mat = np.stack([templates[s] for s in valid_subs], axis=0)
    gen_scores: List[float] = []
    imp_scores: List[float] = []
    for idx, sub in enumerate(valid_subs):
        sims = calib_embs[sub] @ t_mat.T
        gen_scores.extend(sims[:, idx].tolist())
        other_cols = [c for c in range(len(valid_subs)) if c != idx]
        imp_scores.extend(sims[:, other_cols].ravel().tolist())

    eer_info = compute_eer_roc_det(np.asarray(gen_scores), np.asarray(imp_scores))
    return float(eer_info["eer_threshold"]), templates


def evaluate_single_checkpoint(
    ckpt_path: Path,
    subjects_data: List[Dict[str, Any]],
    alphas: List[float],
    uncertain_margin: float,
    window_sec: float,
    step_sec: float,
) -> Dict[str, Any]:
    """Evaluate one trained checkpoint using rec_0 enroll, rec_1 calibrate, rec_2+ test."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    extra = ckpt.get("extra", {})
    id_to_sub = ckpt.get("id_to_sub") or extra.get("id_to_sub") or {}
    id_to_sub = {int(k): str(v) for k, v in id_to_sub.items()}
    num_classes = int(ckpt.get("num_classes") or max(1, len(id_to_sub)))

    model = build_model(cfg, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dcfg = cfg["data"]
    calibrated_thr, _ = calibrate_threshold_on_rec1(model, subjects_data, dcfg)
    seed_val = int(cfg.get("seed", 42))

    alpha_outputs: Dict[float, Dict[str, Any]] = {}
    for alpha in alphas:
        gen_auth_by_sub: Dict[str, float] = {}
        gen_false_lock_by_sub: Dict[str, float] = {}
        time_to_flag_by_sub: Dict[str, float] = {}
        time_to_lock_by_sub: Dict[str, float] = {}
        post_accept_by_sub: Dict[str, float] = {}
        n_flagged = 0
        n_locked = 0
        n_trials = 0

        for i, item in enumerate(subjects_data):
            sub_name = item["subject"]
            intruder = subjects_data[(i + len(subjects_data) // 2) % len(subjects_data)]
            auth = ContinuousAuthenticator(
                model=model,
                seq_len=int(dcfg["seq_len"]),
                target_fs=float(dcfg["target_fs"]),
                bandpass_low=float(dcfg["bandpass_low"]),
                bandpass_high=float(dcfg["bandpass_high"]),
                notch_freq=dcfg.get("notch_freq"),
                beat_before_ms=float(dcfg["beat_before_ms"]),
                beat_after_ms=float(dcfg["beat_after_ms"]),
                threshold=calibrated_thr,
                uncertain_margin=uncertain_margin,
                ema_alpha=float(alpha),
                id_to_sub=id_to_sub,
            )
            try:
                auth.enroll(item["enroll_sig"], orig_fs=item["fs"], subject_name=sub_name)
                gen_stream = np.concatenate(item["test_sigs"], axis=0)
                imp_stream = intruder["test_sigs"][0]

                gen_res = auth.evaluate_stream(
                    gen_stream, orig_fs=item["fs"], window_sec=window_sec, step_sec=step_sec
                )
                tl = gen_res["timeline"]
                if not tl:
                    continue
                gen_auth_by_sub[sub_name] = float(np.mean([d.state == "Authenticated" for d in tl]) * 100.0)
                gen_false_lock_by_sub[sub_name] = float(np.mean([d.state == "Locked" for d in tl]) * 100.0)

                # Genuine rec_2+ -> Intruder rec_2+ takeover
                takeover_res = auth.simulate_intruder_takeover(
                    item["test_sigs"][0],
                    imp_stream,
                    orig_fs=item["fs"],
                    window_sec=window_sec,
                    step_sec=step_sec,
                )
                n_trials += 1
                if takeover_res["time_to_flag_sec"] is not None:
                    n_flagged += 1
                    time_to_flag_by_sub[sub_name] = float(takeover_res["time_to_flag_sec"])
                if takeover_res["time_to_lock_sec"] is not None:
                    n_locked += 1
                    time_to_lock_by_sub[sub_name] = float(takeover_res["time_to_lock_sec"])

                post = [d for d in takeover_res["timeline"] if d.time_sec > takeover_res["switch_sec"]]
                if post:
                    post_accept_by_sub[sub_name] = float(
                        np.mean([d.state == "Authenticated" for d in post]) * 100.0
                    )
            except Exception:
                continue

        gen_auth_vals = list(gen_auth_by_sub.values())
        gen_lock_vals = list(gen_false_lock_by_sub.values())
        ttf_vals = list(time_to_flag_by_sub.values())
        ttl_vals = list(time_to_lock_by_sub.values())
        post_vals = list(post_accept_by_sub.values())

        alpha_outputs[float(alpha)] = {
            "seed": seed_val,
            "checkpoint": str(ckpt_path),
            "calibrated_threshold_rec1": calibrated_thr,
            "n_subjects_evaluated": n_trials,
            "genuine_authenticated_percent": float(np.mean(gen_auth_vals)) if gen_auth_vals else None,
            "genuine_false_lock_percent": float(np.mean(gen_lock_vals)) if gen_lock_vals else None,
            "intruder_flag_rate_percent": float(100.0 * n_flagged / max(1, n_trials)),
            "intruder_lock_rate_percent": float(100.0 * n_locked / max(1, n_trials)),
            "time_to_flag_mean_sec": float(np.mean(ttf_vals)) if ttf_vals else None,
            "time_to_lock_mean_sec": float(np.mean(ttl_vals)) if ttl_vals else None,
            "post_takeover_false_accept_percent": float(np.mean(post_vals)) if post_vals else None,
            "by_subject": {
                "genuine_auth": gen_auth_by_sub,
                "false_lock": gen_false_lock_by_sub,
                "time_to_flag": time_to_flag_by_sub,
                "time_to_lock": time_to_lock_by_sub,
                "post_accept": post_accept_by_sub,
            },
        }
    return {"seed": seed_val, "threshold_rec1": calibrated_thr, "by_alpha": alpha_outputs}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-seed rec_1->rec_2+ Continuous Authentication benchmark."
    )
    parser.add_argument(
        "--checkpoints", type=Path, nargs="+", required=True, help="List of >=3 seed checkpoints."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ecgiddb"))
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.35, 0.50])
    parser.add_argument("--uncertain-margin", type=float, default=0.08)
    parser.add_argument("--window-sec", type=float, default=6.0)
    parser.add_argument("--step-sec", type=float, default=1.0)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("results/runs/continuous_auth_benchmark.json"))
    args = parser.parse_args()

    configure_cpu(4)
    subjects_data = load_multi_visit_subjects(args.raw_dir, max_subjects=args.max_subjects)
    if len(subjects_data) < 2:
        raise RuntimeError("Need >= 2 subjects with >= 3 recordings (rec_0, rec_1, rec_2+).")

    print(
        f"[cont_auth] Loaded {len(subjects_data)} subjects with >=3 recordings (enroll=rec_0, cal=rec_1, test=rec_2+)"
    )
    per_seed_runs = []
    for ckpt_p in args.checkpoints:
        res = evaluate_single_checkpoint(
            ckpt_p,
            subjects_data,
            alphas=args.alphas,
            uncertain_margin=args.uncertain_margin,
            window_sec=args.window_sec,
            step_sec=args.step_sec,
        )
        per_seed_runs.append(res)
        print(f"  seed={res['seed']} | rec_1 calibrated threshold={res['threshold_rec1']:.4f}")

    def _pool_subject_ci(seed_rows: List[Dict[str, Any]], metric_key: str) -> Dict[str, Any]:
        pooled: Dict[str, List[float]] = {}
        for sr in seed_rows:
            for s, v in sr.get("by_subject", {}).get(metric_key, {}).items():
                pooled.setdefault(s, []).append(float(v))
        sub_means = {s: float(np.mean(vs)) for s, vs in pooled.items()}
        return subject_cluster_bootstrap_ci(sub_means, n_boot=1000, seed=42)

    # Aggregate across seeds (mean +/- SD) AND subject-level cluster bootstrap 95% CIs
    aggregated_results = []
    for alpha in args.alphas:
        seed_rows = [r["by_alpha"][float(alpha)] for r in per_seed_runs]
        compact_seed_rows = [{k: v for k, v in sr.items() if k != "by_subject"} for sr in seed_rows]
        agg = {
            "ema_alpha": float(alpha),
            "n_seeds": len(seed_rows),
            "n_subjects_evaluated": int(np.mean([sr["n_subjects_evaluated"] for sr in seed_rows])),
            "calibrated_threshold_rec1": _summary_stats(
                [sr["calibrated_threshold_rec1"] for sr in seed_rows]
            ),
            "genuine_authenticated_percent": _summary_stats(
                [sr["genuine_authenticated_percent"] for sr in seed_rows]
            ),
            "genuine_authenticated_subject_95ci": _pool_subject_ci(seed_rows, "genuine_auth"),
            "genuine_false_lock_percent": _summary_stats(
                [sr["genuine_false_lock_percent"] for sr in seed_rows]
            ),
            "genuine_false_lock_subject_95ci": _pool_subject_ci(seed_rows, "false_lock"),
            "intruder_flag_rate_percent": _summary_stats(
                [sr["intruder_flag_rate_percent"] for sr in seed_rows]
            ),
            "intruder_lock_rate_percent": _summary_stats(
                [sr["intruder_lock_rate_percent"] for sr in seed_rows]
            ),
            "time_to_flag_sec": _summary_stats([sr["time_to_flag_mean_sec"] for sr in seed_rows]),
            "time_to_flag_subject_95ci": _pool_subject_ci(seed_rows, "time_to_flag"),
            "time_to_lock_sec": _summary_stats([sr["time_to_lock_mean_sec"] for sr in seed_rows]),
            "time_to_lock_subject_95ci": _pool_subject_ci(seed_rows, "time_to_lock"),
            "post_takeover_false_accept_percent": _summary_stats(
                [sr["post_takeover_false_accept_percent"] for sr in seed_rows]
            ),
            "per_seed": compact_seed_rows,
        }
        aggregated_results.append(agg)
        print(
            f"[cont_auth] alpha={alpha:.2f} (seeds={len(seed_rows)}) | "
            f"GenuineAuth={agg['genuine_authenticated_percent']['mean']:.2f}+/-{agg['genuine_authenticated_percent']['std']:.2f}% | "
            f"FalseLock={agg['genuine_false_lock_percent']['mean']:.2f}+/-{agg['genuine_false_lock_percent']['std']:.2f}% | "
            f"LockRate={agg['intruder_lock_rate_percent']['mean']:.2f}+/-{agg['intruder_lock_rate_percent']['std']:.2f}% | "
            f"TimeToLock={agg['time_to_lock_sec']['mean']:.2f}+/-{agg['time_to_lock_sec']['std']:.2f}s"
        )

    payload = {
        "protocol": "enroll_rec0_calibrate_rec1_test_rec2plus",
        "raw_dir": str(args.raw_dir),
        "n_multi_visit_subjects": len(subjects_data),
        "n_checkpoints": len(args.checkpoints),
        "window_sec": float(args.window_sec),
        "step_sec": float(args.step_sec),
        "uncertain_margin": float(args.uncertain_margin),
        "results": aggregated_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[cont_auth] Saved benchmark JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
