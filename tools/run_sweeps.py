"""Equal-budget Phase B hyperparameter sweeps & Phase C final cohort evaluation.

Strict PREREGISTRATION.md compliance:
1) Tuning uses ONLY the 20-subject `tuning_subjects` cohort in
   `experiments/splits/tuning_cohort.json` (train on rec_0, select on rec_1+).
2) Every architecture (`cnn_only`, `cnn_param_matched`, `cnn_lstm`, `transformer_only`,
   `cnn_transformer`) gets the exact same trial budget (`--trials`, default 20),
   identical shared hyperparameter space (including sequence length N in {5, 10, 20},
   augmentation on/off, loss in {ce, ce_triplet, arcface}), and equal-effort
   architecture-specific space.
3) Locked selection metric: `selection_score = rank1_percent - eer_percent`.
4) Every completed trial is immediately appended to `results/sweeps/{model}_trials.jsonl`.
5) Re-runs resume seamlessly by skipping completed `trial_id` entries.
6) After selection, `cnn_param_matched` and `cnn_lstm` are matched within +/-5%
   parameters of the selected `cnn_transformer` before final 68-subject evaluation.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import build_or_load_cache, load_cohort_subjects
from src.models import build_model, check_parameter_parity, match_model_to_target_params
from src.utils import count_parameters, load_config
from train import run_training_job

ALL_MODELS = [
    "cnn_only",
    "cnn_param_matched",
    "cnn_lstm",
    "transformer_only",
    "cnn_transformer",
]

SHARED_SPACE: Dict[str, List[Any]] = {
    "seq_len": [5, 10, 20],
    "lr": [3e-4, 5e-4, 1e-3, 2e-3],
    "weight_decay": [1e-5, 1e-4, 5e-4, 1e-3],
    "dropout": [0.1, 0.2, 0.3, 0.4],
    "batch_size": [16, 32, 64],
    "epochs": [25, 40, 60],
    "label_smoothing": [0.0, 0.05, 0.1],
    "loss_type": ["ce", "ce_triplet", "arcface"],
    "augment": [False, True],
}

# Equal-effort architecture-specific search spaces (4 discrete choices per family)
ARCH_SPACES: Dict[str, Dict[str, List[Any]]] = {
    "cnn_only": {
        "cnn_depth": [2, 3, 4],
        "cnn_channels": [24, 32, 40],
        "d_model": [64, 96, 128],
        "pooling_type": ["mean", "attn", "mean_attn"],
    },
    "cnn_param_matched": {
        "matched_cnn_depth": [3, 4, 5],
        "matched_cnn_channels": [32, 40, 48],
        "matched_d_model": [64, 88, 128],
        "pooling_type": ["mean", "attn", "mean_attn"],
    },
    "cnn_lstm": {
        "cnn_depth": [3, 4],
        "cnn_channels": [24, 32, 40],
        "d_model": [64, 96, 128],
        "num_layers": [1, 2, 3],
        "pooling_type": ["mean", "attn", "mean_attn"],
    },
    "transformer_only": {
        "d_model": [64, 96, 128],
        "num_layers": [1, 2, 3],
        "nhead": [2, 4, 8],
        "use_pos_encoding": [True, False],
    },
    "cnn_transformer": {
        "cnn_depth": [3, 4],
        "d_model": [64, 96, 128],
        "num_layers": [1, 2, 3],
        "nhead": [2, 4, 8],
        "use_pos_encoding": [True, False],
        "pooling_type": ["mean_attn", "mean", "attn"],
    },
}


def sample_trial_configs(
    model_name: str,
    n_trials: int = 20,
    search_seed: int = 42,
    smoke: bool = False,
) -> List[Dict[str, Any]]:
    """Deterministically sample `n_trials` hyperparam dicts with identical shared space."""
    if model_name not in ARCH_SPACES:
        raise ValueError(f"Unknown model '{model_name}'; expected one of {ALL_MODELS}")

    shared_rng = random.Random(search_seed)
    arch_seed = search_seed + 101 * (ALL_MODELS.index(model_name) + 1)
    arch_rng = random.Random(arch_seed)

    arch_space = ARCH_SPACES[model_name]
    trials: List[Dict[str, Any]] = []
    for t_idx in range(n_trials):
        shared = {k: shared_rng.choice(v) for k, v in SHARED_SPACE.items()}
        arch = {k: arch_rng.choice(v) for k, v in arch_space.items()}

        if smoke:
            shared["epochs"] = 2
            shared["batch_size"] = min(int(shared["batch_size"]), 32)

        hp: Dict[str, Any] = {
            "trial_id": t_idx,
            "model_name": model_name,
            **shared,
            **arch,
        }
        if model_name == "cnn_param_matched":
            hp["matched_max_channels"] = int(round(int(hp["matched_cnn_channels"]) * 3.6))
        if "d_model" in hp:
            hp["dim_feedforward"] = int(hp["d_model"]) * 2
        trials.append(hp)
    return trials


def apply_trial_to_config(
    base_cfg: Dict[str, Any],
    hp: Dict[str, Any],
    cohort_json: str,
    cohort_split: Optional[str] = "tuning",
    train_seed: int = 42,
    results_dir: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Overlay a trial hyperparameter dict cleanly onto a YAML base config."""
    cfg = copy.deepcopy(base_cfg)
    cfg["seed"] = int(train_seed)
    cfg["data"]["protocol"] = "cross_session"
    cfg["data"]["seq_len"] = int(hp["seq_len"])
    cfg["data"]["cohort_json"] = cohort_json
    cfg["data"]["cohort_split"] = cohort_split
    cfg["data"]["enroll_recs"] = int(hp.get("enroll_recs", 1))

    m = cfg["model"]
    m["name"] = str(hp["model_name"])
    m["dropout"] = float(hp["dropout"])
    loss_type = str(hp["loss_type"]).lower()
    m["head_type"] = "arcface" if loss_type == "arcface" else "softmax"

    for k in (
        "cnn_depth",
        "cnn_channels",
        "max_channels",
        "d_model",
        "dim_feedforward",
        "nhead",
        "num_layers",
        "use_pos_encoding",
        "pooling_type",
        "matched_cnn_depth",
        "matched_cnn_channels",
        "matched_max_channels",
        "matched_d_model",
    ):
        if k in hp:
            m[k] = hp[k]

    tr = cfg["train"]
    tr["lr"] = float(hp["lr"])
    tr["weight_decay"] = float(hp["weight_decay"])
    tr["batch_size"] = int(hp["batch_size"])
    tr["epochs"] = int(hp["epochs"])
    tr["warmup_epochs"] = max(1, int(hp["epochs"]) // 10) if int(hp["epochs"]) >= 10 else 0
    tr["early_stopping_patience"] = min(8, max(3, int(hp["epochs"]) // 4))
    tr["label_smoothing"] = float(hp["label_smoothing"])
    tr["loss_type"] = loss_type
    tr["augment"] = bool(hp["augment"])

    if results_dir is not None:
        tr["results_dir"] = results_dir
    if checkpoint_dir is not None:
        tr["checkpoint_dir"] = checkpoint_dir
    return cfg


def load_completed_trials(jsonl_path: Path) -> Dict[int, Dict[str, Any]]:
    """Read already-logged trials from a JSONL file for resumable sweeps."""
    done: Dict[int, Dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("status") == "ok" and "trial_id" in row:
            done[int(row["trial_id"])] = row
    return done


def freeze_and_match_final_configs(
    sweeps_dir: Path,
    base_cfg: Dict[str, Any],
    cohort_json: str,
    final_num_classes: int = 68,
) -> Dict[str, Any]:
    """Select best validation trial per model and enforce +/-5% param parity vs cnn_transformer."""
    best_by_model: Dict[str, Dict[str, Any]] = {}
    for m in ALL_MODELS:
        done = load_completed_trials(sweeps_dir / f"{m}_trials.jsonl")
        if not done:
            continue
        winner = max(done.values(), key=lambda r: float(r["selection_score"]))
        best_by_model[m] = winner

    if not best_by_model:
        return {"selected": {}, "matched_configs": {}, "parity_report": None}

    matched_configs: Dict[str, Dict[str, Any]] = {}
    for m, win in best_by_model.items():
        matched_configs[m] = apply_trial_to_config(
            base_cfg, win["hyperparams"], cohort_json=cohort_json, cohort_split="final", train_seed=42
        )

    parity_report: Optional[Dict[str, Any]] = None
    if "cnn_transformer" in matched_configs:
        hyb_cfg = copy.deepcopy(matched_configs["cnn_transformer"])
        ref_params = count_parameters(build_model(hyb_cfg, final_num_classes))["trainable"]
        for m in ("cnn_param_matched", "cnn_lstm"):
            if m in matched_configs:
                matched_configs[m] = match_model_to_target_params(
                    matched_configs[m],
                    num_classes=final_num_classes,
                    target_params=ref_params,
                    tolerance=0.05,
                )
        parity_targets = {
            m: matched_configs[m]
            for m in ("cnn_param_matched", "cnn_lstm", "cnn_transformer")
            if m in matched_configs
        }
        if len(parity_targets) >= 2:
            parity_report = check_parameter_parity(
                parity_targets,
                num_classes=final_num_classes,
                reference_model="cnn_transformer",
                tolerance=0.05,
            )

    payload = {
        "selection_metric": "rank1_percent - eer_percent (on 20-subject tuning cohort)",
        "selected": best_by_model,
        "matched_configs": {m: cfg["model"] for m, cfg in matched_configs.items()},
        "matched_full_configs": matched_configs,
        "parity_report": parity_report,
    }
    out_path = sweeps_dir / "best_configs.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if parity_report is not None:
        (sweeps_dir / "final_param_parity.json").write_text(
            json.dumps(parity_report, indent=2), encoding="utf-8"
        )
    return payload


def run_final_cohort_suite(
    sweeps_dir: Path,
    base_cfg: Dict[str, Any],
    ptb_cfg_path: str,
    cohort_json: str,
    final_results_dir: Path,
    device_str: str = "cpu",
    seeds: Optional[List[int]] = None,
    open_set_seeds: Optional[List[int]] = None,
    include_secondary_2rec: bool = True,
) -> None:
    """Execute Phase C final evaluation on locked 68-subject cohort, PTB, Open-Set, and ContAuth."""
    seeds = seeds or [42, 43, 44, 45, 46]
    open_set_seeds = open_set_seeds or [42, 43, 44]
    final_results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path("results/checkpoints_tuned")

    best_path = sweeps_dir / "best_configs.json"
    if not best_path.exists():
        raise FileNotFoundError(f"Missing {best_path}. Run sweep stage first.")
    frozen = json.loads(best_path.read_text(encoding="utf-8"))
    matched_full: Dict[str, Dict[str, Any]] = frozen.get("matched_full_configs", {})

    # Assert disjoint 20 vs 68 cohorts cleanly
    tuning_subs = set(load_cohort_subjects(cohort_json, "tuning"))
    final_subs = set(load_cohort_subjects(cohort_json, "final"))
    assert tuning_subs.isdisjoint(final_subs), "Tuning and final cohorts overlap!"

    ptb_base = load_config(ptb_cfg_path)
    ecg_items, ecg_sum = build_or_load_cache(base_cfg)
    ptb_items, ptb_sum = build_or_load_cache(ptb_base)

    # 1. Primary Cross-Session on locked 68-subject final cohort (5 seeds)
    for seed in seeds:
        for m in ALL_MODELS:
            if m not in matched_full:
                continue
            cfg = copy.deepcopy(matched_full[m])
            cfg["seed"] = int(seed)
            cfg["data"]["cohort_json"] = cohort_json
            cfg["data"]["cohort_split"] = "final"
            cfg["data"]["protocol"] = "cross_session"
            cfg["data"]["enroll_recs"] = 1
            cfg["train"]["results_dir"] = str(final_results_dir)
            cfg["train"]["checkpoint_dir"] = str(ckpt_dir)

            run_name = f"final68_ecgiddb_cross_session_{m}_N{cfg['data']['seq_len']}_s{seed}"
            if (final_results_dir / f"{run_name}.json").exists():
                print(f"[skip] {run_name}")
                continue
            run_training_job(
                cfg,
                run_name=run_name,
                device_str=device_str,
                cached_items=ecg_items,
                cached_summary=ecg_sum,
            )
            _tag_tuned_json(final_results_dir / f"{run_name}.json", tuned=True, extra={"phase": "C_final68"})

    # 2. Optional secondary protocol (enroll rec_0 + rec_1, test rec_2+) on final cohort
    if include_secondary_2rec:
        for seed in seeds:
            for m in ("cnn_param_matched", "cnn_lstm", "cnn_transformer"):
                if m not in matched_full:
                    continue
                cfg = copy.deepcopy(matched_full[m])
                cfg["seed"] = int(seed)
                cfg["data"]["cohort_json"] = cohort_json
                cfg["data"]["cohort_split"] = "final"
                cfg["data"]["protocol"] = "cross_session"
                cfg["data"]["enroll_recs"] = 2
                cfg["train"]["results_dir"] = str(final_results_dir)
                cfg["train"]["checkpoint_dir"] = str(ckpt_dir)

                run_name = f"final68_ecgiddb_cross_session_2rec_{m}_N{cfg['data']['seq_len']}_s{seed}"
                if (final_results_dir / f"{run_name}.json").exists():
                    print(f"[skip] {run_name}")
                    continue
                run_training_job(
                    cfg,
                    run_name=run_name,
                    device_str=device_str,
                    cached_items=ecg_items,
                    cached_summary=ecg_sum,
                )
                _tag_tuned_json(
                    final_results_dir / f"{run_name}.json",
                    tuned=True,
                    extra={"phase": "C_secondary_2rec"},
                )

    # 3. Secondary dataset: PTB Healthy Controls using ECG-ID-selected configs (NO re-tuning!)
    for seed in seeds:
        for m in ("cnn_only", "cnn_param_matched", "cnn_lstm", "cnn_transformer"):
            if m not in matched_full:
                continue
            cfg = copy.deepcopy(ptb_base)
            cfg["seed"] = int(seed)
            cfg["data"]["seq_len"] = matched_full[m]["data"]["seq_len"]
            cfg["model"] = copy.deepcopy(matched_full[m]["model"])
            for tr_k in (
                "lr",
                "weight_decay",
                "batch_size",
                "epochs",
                "warmup_epochs",
                "early_stopping_patience",
                "label_smoothing",
                "loss_type",
                "augment",
            ):
                cfg["train"][tr_k] = matched_full[m]["train"][tr_k]
            cfg["train"]["results_dir"] = str(final_results_dir)
            cfg["train"]["checkpoint_dir"] = str(ckpt_dir)

            run_name = f"tuned_ptbdb_cross_session_{m}_N{cfg['data']['seq_len']}_s{seed}"
            if (final_results_dir / f"{run_name}.json").exists():
                print(f"[skip] {run_name}")
                continue
            run_training_job(
                cfg,
                run_name=run_name,
                device_str=device_str,
                cached_items=ptb_items,
                cached_summary=ptb_sum,
            )
            _tag_tuned_json(final_results_dir / f"{run_name}.json", tuned=True, extra={"phase": "C_ptb"})

    # 4. Tuned 5-fold x 3-seed fixed open-set evaluation
    for fold in range(5):
        for seed in open_set_seeds:
            for m in ("cnn_only", "cnn_param_matched", "cnn_transformer"):
                if m not in matched_full:
                    continue
                cfg = copy.deepcopy(matched_full[m])
                cfg["seed"] = int(seed)
                cfg["data"]["cohort_split"] = None
                cfg["data"]["protocol"] = "open_set"
                cfg["data"]["open_set_fold"] = fold
                cfg["data"]["open_set_split_path"] = f"experiments/splits/open_set_k{fold}.json"
                cfg["data"]["enroll_recs"] = 1
                cfg["train"]["results_dir"] = str(final_results_dir)
                cfg["train"]["checkpoint_dir"] = str(ckpt_dir)

                run_name = f"tuned_ecgiddb_open_set_{m}_N{cfg['data']['seq_len']}_s{seed}_k{fold}"
                if (final_results_dir / f"{run_name}.json").exists():
                    print(f"[skip] {run_name}")
                    continue
                run_training_job(
                    cfg,
                    run_name=run_name,
                    device_str=device_str,
                    cached_items=ecg_items,
                    cached_summary=ecg_sum,
                )
                _tag_tuned_json(
                    final_results_dir / f"{run_name}.json", tuned=True, extra={"phase": "C_open_set"}
                )

    # 5. Tuned Continuous Authentication Benchmark (n = 41 multi-visit subjects)
    if "cnn_transformer" in matched_full:
        n_hyb = matched_full["cnn_transformer"]["data"]["seq_len"]
        ca_ckpts = []
        for seed in open_set_seeds:
            rname = f"final68_ecgiddb_cross_session_cnn_transformer_N{n_hyb}_s{seed}"
            cpath = ckpt_dir / rname / "best_checkpoint.pt"
            if cpath.exists():
                ca_ckpts.append(str(cpath))
        if ca_ckpts:
            cmd = [
                sys.executable,
                "tools/eval_continuous_auth.py",
                "--checkpoints",
                *ca_ckpts,
                "--raw-dir",
                "data/raw/ecgiddb",
                "--out-json",
                str(final_results_dir / "continuous_auth_benchmark.json"),
            ]
            print(f"[cont_auth] Running tuned benchmark: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)


def _tag_tuned_json(json_path: Path, tuned: bool, extra: Dict[str, Any]) -> None:
    if not json_path.exists():
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["tuned"] = bool(tuned)
    data.update(extra)
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run equal-budget Phase B sweeps and Phase C eval.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ptb-config", type=str, default="configs/ptb.yaml")
    parser.add_argument("--cohort-json", type=str, default="experiments/splits/tuning_cohort.json")
    parser.add_argument("--sweeps-dir", type=Path, default=Path("results/sweeps"))
    parser.add_argument("--final-results-dir", type=Path, default=Path("results/runs_tuned"))
    parser.add_argument("--models", type=str, nargs="+", default=ALL_MODELS)
    parser.add_argument("--trials", type=int, default=20, help="Trials per architecture (preregistered=20).")
    parser.add_argument("--max-trials", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--search-seed", type=int, default=42)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--smoke", action="store_true", help="Fast 2-epoch local smoke test trials.")
    parser.add_argument(
        "--stage",
        type=str,
        default="sweep",
        choices=["sweep", "finalize", "final", "all"],
        help="sweep=20-subject tuning | finalize=lock & param-match best | final=68-sub+PTB+OS+CA",
    )
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    args.sweeps_dir.mkdir(parents=True, exist_ok=True)
    effective_trials = int(args.max_trials) if args.max_trials is not None else int(args.trials)

    # Assert disjointness upfront before touching any data
    tuning_subs = load_cohort_subjects(args.cohort_json, "tuning")
    final_subs = load_cohort_subjects(args.cohort_json, "final")
    assert set(tuning_subs).isdisjoint(set(final_subs)), "Tuning and final cohorts must be disjoint!"

    if args.stage in ("sweep", "all"):
        cached_items, cached_summary = build_or_load_cache(base_cfg)
        sweep_ckpts = str(args.sweeps_dir / "_checkpoints")
        sweep_runs = str(args.sweeps_dir / "_runs")

        for model_name in args.models:
            jsonl_path = args.sweeps_dir / f"{model_name}_trials.jsonl"
            completed = load_completed_trials(jsonl_path)
            trials = sample_trial_configs(
                model_name=model_name,
                n_trials=effective_trials,
                search_seed=int(args.search_seed),
                smoke=bool(args.smoke),
            )
            print(
                f"\n[sweep] Model={model_name} | Total trials={len(trials)} | "
                f"Already completed={len(completed)} | Cohort=tuning ({len(tuning_subs)} subjects)"
            )
            for hp in trials:
                tid = int(hp["trial_id"])
                if tid in completed:
                    print(f"  [skip] {model_name} trial {tid} already logged.")
                    continue

                t0 = time.perf_counter()
                trial_cfg = apply_trial_to_config(
                    base_cfg,
                    hp,
                    cohort_json=args.cohort_json,
                    cohort_split="tuning",
                    train_seed=int(args.train_seed),
                    results_dir=sweep_runs,
                    checkpoint_dir=sweep_ckpts,
                )
                run_name = f"sweep_{model_name}_t{tid:02d}_N{hp['seq_len']}_{hp['loss_type']}"
                res = run_training_job(
                    trial_cfg,
                    run_name=run_name,
                    device_str=args.device,
                    cached_items=cached_items,
                    cached_summary=cached_summary,
                    is_smoke=args.smoke,
                    save_json=False,
                    save_viz=False,
                    quiet=True,
                )
                elapsed = time.perf_counter() - t0
                r1 = float(res["closed_set"]["rank1_percent"])
                eer = float(res["verification"]["eer_percent"])
                score = r1 - eer

                record = {
                    "status": "ok",
                    "trial_id": tid,
                    "model_name": model_name,
                    "search_seed": int(args.search_seed),
                    "train_seed": int(args.train_seed),
                    "cohort_split": "tuning",
                    "n_tuning_subjects": len(tuning_subs),
                    "hyperparams": hp,
                    "params_trainable": int(res["params"]["trainable"]),
                    "val_rank1_percent": r1,
                    "val_eer_percent": eer,
                    "selection_score": score,
                    "mean_epoch_time_sec": res.get("mean_epoch_time_sec"),
                    "duration_sec": round(elapsed, 2),
                }
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                print(
                    f"  [trial {tid:02d}/{len(trials)-1:02d}] N={hp['seq_len']} aug={int(hp['augment'])} "
                    f"loss={hp['loss_type']:10s} | params={record['params_trainable']:,} | "
                    f"val R1={r1:.2f}% EER={eer:.2f}% | Score={score:+.2f} ({elapsed:.1f}s)"
                )

    if args.stage in ("finalize", "final", "all"):
        summary = freeze_and_match_final_configs(
            sweeps_dir=args.sweeps_dir,
            base_cfg=base_cfg,
            cohort_json=args.cohort_json,
            final_num_classes=len(final_subs),
        )
        print("\n[finalize] Best validation configs per architecture:")
        for m, row in summary.get("selected", {}).items():
            print(
                f"  {m:18s}: trial={row['trial_id']:02d} N={row['hyperparams']['seq_len']} "
                f"loss={row['hyperparams']['loss_type']} aug={row['hyperparams']['augment']} "
                f"score={row['selection_score']:+.2f} (R1={row['val_rank1_percent']:.2f}%, EER={row['val_eer_percent']:.2f}%)"
            )
        if summary.get("parity_report"):
            pr = summary["parity_report"]
            print(
                f"[parity] All matched within +/-5%: {pr['all_within_tolerance']} (ref={pr['reference_params']:,})"
            )

    if args.stage in ("final", "all"):
        run_final_cohort_suite(
            sweeps_dir=args.sweeps_dir,
            base_cfg=base_cfg,
            ptb_cfg_path=args.ptb_config,
            cohort_json=args.cohort_json,
            final_results_dir=args.final_results_dir,
            device_str=args.device,
        )


if __name__ == "__main__":
    main()
