"""Quantified Continuous Authentication & Intruder-Takeover Benchmark (Part B).

Evaluates sliding-window ContinuousAuthenticator across ALL multi-recording subjects
on strictly unseen probe recordings (`rec_2` genuine + paired impostor takeover),
sweeping EMA smoothing alpha values and reporting:
  - Genuine Session Time-in-Authenticated (%), False Lock Rate (%)
  - Intruder Flag Rate (%), Lock Rate (%)
  - Time-to-Flag (s) and Time-to-Lock (s): mean, std, median, p95
  - Post-Takeover False Accept Window Rate (%)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import wfdb

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.continuous_auth import ContinuousAuthenticator
from src.dataset import _natural_sort_key
from src.models import build_model
from src.utils import configure_cpu


def _summary_stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "std": None, "median": None, "p95": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def load_subject_pairs(raw_dir: Path, max_subjects: int | None = None) -> List[Dict[str, Any]]:
    by_sub: Dict[str, List[Path]] = {}
    for hea in sorted(raw_dir.rglob("*.hea"), key=lambda p: _natural_sort_key(str(p))):
        by_sub.setdefault(hea.parent.name, []).append(hea)

    pairs = []
    for sub in sorted(by_sub.keys(), key=_natural_sort_key):
        recs = sorted(by_sub[sub], key=lambda p: _natural_sort_key(p.stem))
        if len(recs) < 2:
            continue
        r0 = wfdb.rdrecord(str(recs[0].with_suffix("")))
        r1 = wfdb.rdrecord(str(recs[1].with_suffix("")))
        pairs.append(
            {
                "subject": sub,
                "fs": float(r0.fs),
                "enroll_sig": r0.p_signal[:, 0].astype(np.float32),
                "probe_sig": r1.p_signal[:, 0].astype(np.float32),
            }
        )
        if max_subjects is not None and len(pairs) >= max_subjects:
            break
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Continuous Authentication & Intruder Takeover.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ecgiddb"))
    parser.add_argument("--threshold", type=float, default=None, help="Override verification threshold (e.g. val EER operating point).")
    parser.add_argument("--eval-json", type=Path, default=None, help="Optional run JSON to pull eer_threshold automatically.")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.35, 0.50])
    parser.add_argument("--uncertain-margin", type=float, default=0.08)
    parser.add_argument("--window-sec", type=float, default=6.0)
    parser.add_argument("--step-sec", type=float, default=1.0)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("results/runs/continuous_auth_benchmark.json"))
    args = parser.parse_args()

    configure_cpu(4)
    ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    extra = ckpt.get("extra", {})
    id_to_sub = ckpt.get("id_to_sub") or extra.get("id_to_sub") or {}
    id_to_sub = {int(k): str(v) for k, v in id_to_sub.items()}
    num_classes = int(ckpt.get("num_classes") or max(1, len(id_to_sub)))

    model = build_model(cfg, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    threshold = args.threshold
    if threshold is None and args.eval_json and args.eval_json.exists():
        run_data = json.loads(args.eval_json.read_text(encoding="utf-8"))
        threshold = float(run_data["verification"]["eer_threshold"])
    if threshold is None:
        threshold = 0.45

    pairs = load_subject_pairs(args.raw_dir, max_subjects=args.max_subjects)
    if len(pairs) < 2:
        raise RuntimeError("Need at least 2 multi-recording subjects for genuine/intruder continuous-auth benchmark.")

    dcfg = cfg["data"]
    alpha_results: List[Dict[str, Any]] = []

    for alpha in args.alphas:
        gen_auth_rates: List[float] = []
        gen_false_lock_rates: List[float] = []
        gen_mean_trust: List[float] = []
        time_to_flag_list: List[float] = []
        time_to_lock_list: List[float] = []
        post_takeover_accept_rates: List[float] = []
        n_flagged = 0
        n_locked = 0
        n_trials = 0

        for i, item in enumerate(pairs):
            intruder = pairs[(i + len(pairs) // 2) % len(pairs)]
            auth = ContinuousAuthenticator(
                model=model,
                seq_len=int(dcfg["seq_len"]),
                target_fs=float(dcfg["target_fs"]),
                bandpass_low=float(dcfg["bandpass_low"]),
                bandpass_high=float(dcfg["bandpass_high"]),
                notch_freq=dcfg.get("notch_freq"),
                beat_before_ms=float(dcfg["beat_before_ms"]),
                beat_after_ms=float(dcfg["beat_after_ms"]),
                threshold=float(threshold),
                uncertain_margin=float(args.uncertain_margin),
                ema_alpha=float(alpha),
                id_to_sub=id_to_sub,
            )
            try:
                auth.enroll(item["enroll_sig"], orig_fs=item["fs"], subject_name=item["subject"])
                # 1. Genuine unseen session stream
                gen_res = auth.evaluate_stream(
                    item["probe_sig"], orig_fs=item["fs"], window_sec=args.window_sec, step_sec=args.step_sec
                )
                tl = gen_res["timeline"]
                if not tl:
                    continue
                gen_auth_rates.append(float(np.mean([d.state == "Authenticated" for d in tl]) * 100.0))
                gen_false_lock_rates.append(float(np.mean([d.state == "Locked" for d in tl]) * 100.0))
                gen_mean_trust.append(float(np.mean([d.trust_score for d in tl])))

                # 2. Genuine -> Intruder takeover stream
                takeover_res = auth.simulate_intruder_takeover(
                    item["probe_sig"],
                    intruder["probe_sig"],
                    orig_fs=item["fs"],
                    window_sec=args.window_sec,
                    step_sec=args.step_sec,
                )
                n_trials += 1
                if takeover_res["time_to_flag_sec"] is not None:
                    n_flagged += 1
                    time_to_flag_list.append(float(takeover_res["time_to_flag_sec"]))
                if takeover_res["time_to_lock_sec"] is not None:
                    n_locked += 1
                    time_to_lock_list.append(float(takeover_res["time_to_lock_sec"]))

                post = [d for d in takeover_res["timeline"] if d.time_sec > takeover_res["switch_sec"]]
                if post:
                    post_takeover_accept_rates.append(
                        float(np.mean([d.state == "Authenticated" for d in post]) * 100.0)
                    )
            except Exception:
                continue

        blk = {
            "ema_alpha": float(alpha),
            "threshold": float(threshold),
            "uncertain_margin": float(args.uncertain_margin),
            "n_subjects_evaluated": int(n_trials),
            "genuine_authenticated_percent": _summary_stats(gen_auth_rates),
            "genuine_false_lock_percent": _summary_stats(gen_false_lock_rates),
            "genuine_mean_trust": _summary_stats(gen_mean_trust),
            "intruder_flag_rate_percent": float(100.0 * n_flagged / max(1, n_trials)),
            "intruder_lock_rate_percent": float(100.0 * n_locked / max(1, n_trials)),
            "time_to_flag_sec": _summary_stats(time_to_flag_list),
            "time_to_lock_sec": _summary_stats(time_to_lock_list),
            "post_takeover_false_accept_percent": _summary_stats(post_takeover_accept_rates),
        }
        alpha_results.append(blk)
        print(
            f"[cont_auth] alpha={alpha:.2f} | N={n_trials} | GenuineAuth={blk['genuine_authenticated_percent']['mean']:.1f}% "
            f"| FalseLock={blk['genuine_false_lock_percent']['mean']:.1f}% | LockRate={blk['intruder_lock_rate_percent']:.1f}% "
            f"| TimeToFlag={blk['time_to_flag_sec']['mean']}s | TimeToLock={blk['time_to_lock_sec']['mean']}s"
        )

    payload = {
        "checkpoint": str(args.checkpoint),
        "raw_dir": str(args.raw_dir),
        "window_sec": float(args.window_sec),
        "step_sec": float(args.step_sec),
        "threshold": float(threshold),
        "results": alpha_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[cont_auth] Saved benchmark JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
