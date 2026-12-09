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
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--stage", choices=["all", "cross_session", "open_set", "ptb", "eval"], default="all")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    py = sys.executable
    runs_dir = Path("results/runs")

    # 1. Primary dataset (ECG-ID): Cross-session leak-free comparison across 3+ seeds
    if args.stage in ("all", "cross_session"):
        cs_models = ["cnn_only", "cnn_param_matched", "transformer_only", "cnn_lstm", "cnn_transformer"]
        for seed in args.seeds:
            for model in cs_models:
                run_name = f"ecgiddb_cross_session_{model}_N5_softmax_pos1_s{seed}"
                if args.skip_existing and (runs_dir / f"{run_name}.json").exists():
                    print(f"[skip] {run_name} already exists.")
                    continue
                cmd = [
                    py, "train.py",
                    "--config", "configs/default.yaml",
                    "--protocol", "cross_session",
                    "--model", model,
                    "--seed", str(seed),
                    "--epochs", str(args.epochs),
                    "--run-name", run_name,
                ]
                if seed == args.seeds[0] and model == "cnn_transformer":
                    cmd.extend(["--save-demo-ckpt", "assets/demo_checkpoint.pt"])
                run_cmd(cmd)

    # 2. Subject-Disjoint Open-Set Protocol across seeds (70% known / 15% val-unk / 15% test-unk)
    if args.stage in ("all", "open_set"):
        for seed in args.seeds:
            for model in ["cnn_only", "cnn_param_matched", "cnn_transformer"]:
                run_name = f"ecgiddb_open_set_{model}_N5_softmax_pos1_s{seed}"
                if args.skip_existing and (runs_dir / f"{run_name}.json").exists():
                    print(f"[skip] {run_name} already exists.")
                    continue
                run_cmd([
                    py, "train.py",
                    "--config", "configs/default.yaml",
                    "--protocol", "open_set",
                    "--model", model,
                    "--seed", str(seed),
                    "--epochs", str(args.epochs),
                    "--run-name", run_name,
                ])

    # 3. Secondary dataset generalization: PhysioNet PTB Healthy Controls
    if args.stage in ("all", "ptb"):
        for seed in args.seeds:
            for model in ["cnn_only", "cnn_param_matched", "cnn_transformer"]:
                run_name = f"ptbdb_cross_session_{model}_N5_softmax_pos1_s{seed}"
                if args.skip_existing and (runs_dir / f"{run_name}.json").exists():
                    print(f"[skip] {run_name} already exists.")
                    continue
                run_cmd([
                    py, "train.py",
                    "--config", "configs/ptb.yaml",
                    "--protocol", "cross_session",
                    "--model", model,
                    "--seed", str(seed),
                    "--epochs", str(args.epochs),
                    "--run-name", run_name,
                ])

    # 4. Quantified Continuous Authentication & Intruder Takeover Benchmark
    if args.stage in ("all", "eval"):
        first_run = f"ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s{args.seeds[0]}"
        ckpt_path = Path("results/checkpoints") / first_run / "best_checkpoint.pt"
        eval_json = runs_dir / f"{first_run}.json"
        if ckpt_path.exists():
            run_cmd([
                py, "tools/eval_continuous_auth.py",
                "--checkpoint", str(ckpt_path),
                "--eval-json", str(eval_json),
                "--raw-dir", "data/raw/ecgiddb",
            ])

        # 5. Regenerate all statistical tables & 300 dpi figures
        run_cmd([py, "tools/make_tables.py"])


if __name__ == "__main__":
    main()
