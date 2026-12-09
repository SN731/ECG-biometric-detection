"""Multi-seed, multi-protocol, and multi-dataset experiment runner for SCOPUS evaluation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full multi-seed ECG biometric benchmarks.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--open-set-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--open-set-folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--stage", choices=["all", "cross_session", "open_set", "ptb", "eval"], default="all")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    py = sys.executable
    runs_dir = Path("results/runs")

    # 1. Primary dataset (ECG-ID): Cross-session leak-free comparison across 5 seeds (42..46)
    if args.stage in ("all", "cross_session"):
        cs_models = ["cnn_only", "cnn_param_matched", "transformer_only", "cnn_lstm", "cnn_transformer"]
        for seed in args.seeds:
            for model in cs_models:
                run_name = f"ecgiddb_cross_session_{model}_N5_softmax_pos1_s{seed}"
                if args.skip_existing and (runs_dir / f"{run_name}.json").exists():
                    print(f"[skip] {run_name} already exists.")
                    continue
                cmd = [
                    py,
                    "train.py",
                    "--config",
                    "configs/default.yaml",
                    "--protocol",
                    "cross_session",
                    "--model",
                    model,
                    "--seed",
                    str(seed),
                    "--epochs",
                    str(args.epochs),
                    "--run-name",
                    run_name,
                ]
                if seed == args.seeds[0] and model == "cnn_transformer":
                    cmd.extend(["--save-demo-ckpt", "assets/demo_checkpoint.pt"])
                run_cmd(cmd)

    # 2. Fixed 5-fold open-set protocol across 5 partitions x 3 seeds
    if args.stage in ("all", "open_set"):
        for fold in args.open_set_folds:
            for seed in args.open_set_seeds:
                for model in ["cnn_only", "cnn_param_matched", "cnn_transformer"]:
                    run_name = f"ecgiddb_open_set_{model}_N5_softmax_pos1_s{seed}_k{fold}"
                    if args.skip_existing and (runs_dir / f"{run_name}.json").exists():
                        print(f"[skip] {run_name} already exists.")
                        continue
                    run_cmd(
                        [
                            py,
                            "train.py",
                            "--config",
                            "configs/default.yaml",
                            "--protocol",
                            "open_set",
                            "--open-set-fold",
                            str(fold),
                            "--model",
                            model,
                            "--seed",
                            str(seed),
                            "--epochs",
                            str(args.epochs),
                            "--run-name",
                            run_name,
                        ]
                    )

    # 3. Secondary dataset generalization: PhysioNet PTB Healthy Controls across 5 seeds
    if args.stage in ("all", "ptb"):
        for seed in args.seeds:
            for model in ["cnn_only", "cnn_param_matched", "cnn_transformer"]:
                run_name = f"ptbdb_cross_session_{model}_N5_softmax_pos1_s{seed}"
                if args.skip_existing and (runs_dir / f"{run_name}.json").exists():
                    print(f"[skip] {run_name} already exists.")
                    continue
                run_cmd(
                    [
                        py,
                        "train.py",
                        "--config",
                        "configs/ptb.yaml",
                        "--protocol",
                        "cross_session",
                        "--model",
                        model,
                        "--seed",
                        str(seed),
                        "--epochs",
                        str(args.epochs),
                        "--run-name",
                        run_name,
                    ]
                )

    # 4. Quantified Continuous Authentication across >=3 seed checkpoints (rec_1 cal -> rec_2+ test)
    if args.stage in ("all", "eval"):
        ckpts = []
        for seed in args.seeds:
            run_name = f"ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s{seed}"
            p = Path("results/checkpoints") / run_name / "best_checkpoint.pt"
            if p.exists():
                ckpts.append(str(p))
        if len(ckpts) >= 1:
            run_cmd(
                [
                    py,
                    "tools/eval_continuous_auth.py",
                    "--checkpoints",
                    *ckpts,
                    "--raw-dir",
                    "data/raw/ecgiddb",
                ]
            )

        run_cmd([py, "tools/make_tables.py"])


if __name__ == "__main__":
    main()
