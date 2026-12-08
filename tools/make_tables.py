"""Generate publication-ready CSV/Markdown tables and 300 dpi figures from results/runs/*.json.

Reads ONLY verified run JSONs; never fabricates numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


def load_run_jsons(runs_dir: Path) -> List[Dict[str, Any]]:
    runs = []
    for p in sorted(runs_dir.glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_json_path"] = str(p)
        runs.append(data)
    return runs


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{float(val):.{digits}f}"


def save_df_csv_md(df: pd.DataFrame, csv_path: Path, md_path: Path, title: str) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    lines = [f"# {title}", ""]
    if df.empty:
        lines.append("_No matching experiment runs found yet._")
    else:
        headers = list(df.columns)
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, row in df.iterrows():
            vals = [str(row[c]) for c in headers]
            lines.append("| " + " | ".join(vals) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_tables(runs: List[Dict[str, Any]], tables_dir: Path) -> None:
    # 1. Baseline comparison table
    comp_rows = []
    ablation_rows = []
    drift_rows = []

    for r in runs:
        cfg = r.get("config", {})
        mcfg = cfg.get("model", {})
        dcfg = cfg.get("data", {})
        cs = r.get("closed_set", {})
        ver = r.get("verification", {})
        oset = r.get("open_set", {})
        lat = r.get("cpu_latency", {})

        comp_rows.append(
            {
                "Run": r.get("run_name", Path(r["_json_path"]).stem),
                "Model": r.get("model_name"),
                "Params": r.get("params", {}).get("trainable"),
                "Size (MB)": _fmt(r.get("checkpoint_size_mb"), 2),
                "Epoch (s)": _fmt(r.get("mean_epoch_time_sec"), 2),
                "Latency (ms/seq)": _fmt(lat.get("ms_per_sequence"), 2),
                "Rank-1 (%)": _fmt(cs.get("rank1_percent"), 2),
                "Rank-5 (%)": _fmt(cs.get("rank5_percent"), 2),
                "Verif EER (%)": _fmt(ver.get("eer_percent"), 2),
                "AUROC": _fmt(ver.get("auroc"), 4),
                "Open-Set EER (%)": _fmt(oset.get("eer_percent"), 2),
            }
        )

        if r.get("model_name") == "cnn_transformer":
            ablation_rows.append(
                {
                    "Run": r.get("run_name"),
                    "SeqLen (N)": dcfg.get("seq_len"),
                    "PosEnc": mcfg.get("use_pos_encoding", True),
                    "Head": mcfg.get("head_type", "softmax"),
                    "CNN Depth": mcfg.get("cnn_depth"),
                    "Layers": mcfg.get("num_layers"),
                    "Heads": mcfg.get("nhead"),
                    "Params": r.get("params", {}).get("trainable"),
                    "Rank-1 (%)": _fmt(cs.get("rank1_percent"), 2),
                    "Verif EER (%)": _fmt(ver.get("eer_percent"), 2),
                }
            )

        # Drift rows (real + simulated clearly tagged)
        drift = r.get("drift", {})
        base_row = {
            "Run": r.get("run_name"),
            "Model": r.get("model_name"),
            "Clean Rank-1 (%)": _fmt(cs.get("rank1_percent"), 2),
            "Clean EER (%)": _fmt(ver.get("eer_percent"), 2),
        }
        for key, blk in drift.get("real_sessions", {}).items():
            base_row[f"Real:{key} R1%"] = _fmt(blk.get("rank1_percent"), 2)
        for key, blk in drift.get("simulated_perturbations", {}).items():
            base_row[f"Sim:{key} R1%"] = _fmt(blk.get("rank1_percent"), 2)
        drift_rows.append(base_row)

    save_df_csv_md(
        pd.DataFrame(comp_rows),
        tables_dir / "baseline_comparison.csv",
        tables_dir / "baseline_comparison.md",
        "Baseline & Proposed Model Comparison",
    )
    save_df_csv_md(
        pd.DataFrame(ablation_rows),
        tables_dir / "ablation_study.csv",
        tables_dir / "ablation_study.md",
        "CNN-Transformer Ablation Study",
    )
    save_df_csv_md(
        pd.DataFrame(drift_rows),
        tables_dir / "drift_robustness.csv",
        tables_dir / "drift_robustness.md",
        "Temporal Drift Robustness (Real Session Gap vs Simulated Perturbations)",
    )


def build_figures(runs: List[Dict[str, Any]], runs_dir: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not runs:
        return

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. ROC & DET curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    for r in runs:
        ver = r.get("verification", {})
        roc = ver.get("roc", {})
        det = ver.get("det", {})
        lbl = f"{r.get('run_name')} (EER={ver.get('eer_percent', 0):.2f}%)"
        if roc.get("fpr") and roc.get("tpr"):
            ax1.plot(roc["fpr"], roc["tpr"], linewidth=1.8, label=lbl)
        if det.get("fpr") and det.get("fnr"):
            ax2.plot(np.array(det["fpr"]) * 100.0, np.array(det["fnr"]) * 100.0, linewidth=1.8, label=lbl)

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax1.set_title("Verification ROC Curves")
    ax1.set_xlabel("False Acceptance Rate (FAR)")
    ax1.set_ylabel("True Acceptance Rate (1 - FRR)")
    ax1.legend(fontsize=7, loc="lower right")

    ax2.plot([0, 100], [0, 100], "k--", alpha=0.5, label="EER line")
    ax2.set_title("Detection Error Tradeoff (DET)")
    ax2.set_xlabel("False Acceptance Rate (%)")
    ax2.set_ylabel("False Rejection Rate (%)")
    ax2.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_det_curves.png", dpi=300)
    plt.close(fig)

    # 2. Accuracy & EER comparison bar chart
    names = [r.get("run_name", "run") for r in runs]
    r1_vals = [r.get("closed_set", {}).get("rank1_percent", 0.0) for r in runs]
    eer_vals = [r.get("verification", {}).get("eer_percent", 0.0) for r in runs]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.4), 4.5), dpi=300)
    w = 0.36
    ax.bar(x - w / 2, r1_vals, width=w, label="Rank-1 Accuracy (%)", color="#1f77b4")
    ax.bar(x + w / 2, eer_vals, width=w, label="Verification EER (%)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Closed-Set Rank-1 Accuracy vs Verification EER")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "accuracy_eer_bars.png", dpi=300)
    plt.close(fig)

    # 3. Drift robustness plot (simulated SNR + baseline + HR)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    conds = ["Clean", "Sim:awgn_snr_20dB", "Sim:awgn_snr_15dB", "Sim:awgn_snr_10dB", "Sim:baseline_wander", "Sim:hr_scale_0.9", "Sim:hr_scale_1.1"]
    for r in runs:
        sim = r.get("drift", {}).get("simulated_perturbations", {})
        y_vals = [r.get("closed_set", {}).get("rank1_percent", np.nan)]
        valid_x, valid_y = [0], [y_vals[0]]
        for idx, c in enumerate(conds[1:], start=1):
            key = c.replace("Sim:", "")
            if key in sim:
                valid_x.append(idx)
                valid_y.append(sim[key]["rank1_percent"])
        ax.plot(valid_x, valid_y, marker="o", linewidth=1.8, label=r.get("run_name"))

    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Closed-Set Rank-1 Accuracy (%)")
    ax.set_title("Robustness Under Controlled Perturbations (Simulated Drift)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "drift_robustness.png", dpi=300)
    plt.close(fig)

    # 4 & 5. t-SNE embeddings + example beats + attention map from best/latest cnn_transformer viz
    viz_candidates = sorted(runs_dir.glob("*cnn_transformer*_viz.npz")) or sorted(runs_dir.glob("*_viz.npz"))
    if viz_candidates:
        viz = np.load(viz_candidates[-1])
        embs = viz["test_embeddings"]
        lbls = viz["test_labels"]
        if embs.shape[0] >= 10:
            perplexity = min(20, max(3, embs.shape[0] // 4))
            proj = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(embs)
            fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
            scatter = ax.scatter(proj[:, 0], proj[:, 1], c=lbls, cmap="tab20", s=22, alpha=0.85)
            ax.set_title("t-SNE Projection of Test Biometric Embeddings")
            ax.set_xlabel("t-SNE Dimension 1")
            ax.set_ylabel("t-SNE Dimension 2")
            fig.colorbar(scatter, ax=ax, label="Subject ID")
            fig.tight_layout()
            fig.savefig(fig_dir / "tsne_embeddings.png", dpi=300)
            plt.close(fig)

        if "sample_sequences" in viz and viz["sample_sequences"].shape[0] > 0:
            seq0 = viz["sample_sequences"][0]  # (N, L)
            has_attn = "sample_attn" in viz and viz["sample_attn"].shape[0] > 0
            ncols = 2 if has_attn else 1
            fig, axes = plt.subplots(1, ncols, figsize=(10 if has_attn else 6, 4), dpi=300)
            ax_b = axes[0] if has_attn else axes
            for b_idx in range(seq0.shape[0]):
                ax_b.plot(seq0[b_idx] + b_idx * 3.0, linewidth=1.1, label=f"Beat {b_idx+1}")
            ax_b.set_title("Example Preprocessed N-Beat Input Sequence")
            ax_b.set_xlabel("Sample Index (250 Hz)")
            ax_b.set_ylabel("Normalized Amplitude + Offset")
            ax_b.legend(fontsize=7, loc="upper right")

            if has_attn:
                attn = viz["sample_attn"][0].mean(axis=0)  # Average across heads -> (N, N)
                ax_a = axes[1]
                im = ax_a.imshow(attn, cmap="viridis", vmin=0.0)
                ax_a.set_title("Transformer Inter-Beat Self-Attention Map")
                ax_a.set_xlabel("Key Beat Position")
                ax_a.set_ylabel("Query Beat Position")
                fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)

            fig.tight_layout()
            fig.savefig(fig_dir / "example_beats_and_attention.png", dpi=300)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CSV/Markdown tables and 300 dpi figures.")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    runs = load_run_jsons(args.runs_dir)
    if not runs:
        print(f"[make_tables] No result JSONs found in {args.runs_dir}. Run train.py first.")
        return

    build_tables(runs, args.tables_dir)
    build_figures(runs, args.runs_dir, args.figures_dir)
    print(f"[make_tables] Processed {len(runs)} run JSON(s) -> {args.tables_dir} and {args.figures_dir}")


if __name__ == "__main__":
    main()
