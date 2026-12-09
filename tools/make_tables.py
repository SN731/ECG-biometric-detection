"""Generate publication-ready CSV/Markdown tables, statistical tests, and 300 dpi figures.

Reads ONLY verified run JSONs in `results/runs/` (excluding benchmark sidecars); never fabricates numbers.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.manifold import TSNE


def load_run_jsons(runs_dir: Path) -> List[Dict[str, Any]]:
    runs = []
    for p in sorted(runs_dir.glob("*.json")):
        if p.name == "continuous_auth_benchmark.json":
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "closed_set" not in data or "verification" not in data:
            continue
        data["_json_path"] = str(p)
        runs.append(data)
    return runs


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{float(val):.{digits}f}"


def _mean_sd_ci(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    n = arr.size
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95": None}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": mean, "sd": 0.0, "ci95": None}
    sd = float(np.std(arr, ddof=1))
    sem = sd / np.sqrt(n)
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * sem)
    return {"n": n, "mean": mean, "sd": sd, "ci95": ci95}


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


def _paired_test(a: List[float], b: List[float]) -> Dict[str, Any]:
    if len(a) < 2 or len(a) != len(b):
        return {"t_p": None, "w_p": None}
    diff = np.asarray(a) - np.asarray(b)
    if np.allclose(diff, 0.0):
        return {"t_p": 1.0, "w_p": 1.0}
    _, t_p = stats.ttest_rel(a, b)
    try:
        _, w_p = stats.wilcoxon(a, b)
    except ValueError:
        w_p = None
    return {"t_p": float(t_p), "w_p": float(w_p) if w_p is not None else None}


def build_tables(runs: List[Dict[str, Any]], tables_dir: Path, runs_dir: Path) -> None:
    comp_rows = []
    ablation_rows = []
    drift_rows = []
    open_set_rows = []

    # Group runs for multi-seed summary
    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)

    for r in runs:
        cfg = r.get("config", {})
        mcfg = cfg.get("model", {})
        dcfg = cfg.get("data", {})
        cs = r.get("closed_set", {})
        ver = r.get("verification", {})
        oset = r.get("open_set", {})
        lat = r.get("cpu_latency", {})
        proto = r.get("protocol", dcfg.get("protocol", "cross_session"))
        ds = r.get("dataset", dcfg.get("dataset", "ecgiddb"))

        key = (
            ds,
            proto,
            r.get("model_name"),
            mcfg.get("head_type", "softmax"),
            bool(mcfg.get("use_pos_encoding", True)),
            int(dcfg.get("seq_len", 5)),
        )
        grouped[key].append(r)

        comp_rows.append(
            {
                "Run": r.get("run_name", Path(r["_json_path"]).stem),
                "Dataset": ds,
                "Protocol": proto,
                "Seed": r.get("seed", cfg.get("seed", 42)),
                "Model": r.get("model_name"),
                "Params": r.get("params", {}).get("trainable"),
                "Epoch (s)": _fmt(r.get("mean_epoch_time_sec"), 2),
                "Latency (ms/seq)": _fmt(lat.get("ms_per_sequence"), 2),
                "Rank-1 (%)": _fmt(cs.get("rank1_percent"), 2),
                "Rank-5 (%)": _fmt(cs.get("rank5_percent"), 2),
                "Verif EER (%)": _fmt(ver.get("eer_percent"), 2),
                "AUROC": _fmt(ver.get("auroc"), 4),
                "Open-Set EER (%)": _fmt(oset.get("eer_percent"), 2) if oset.get("subject_disjoint") else "N/A",
            }
        )

        if r.get("model_name") == "cnn_transformer":
            ablation_rows.append(
                {
                    "Run": r.get("run_name"),
                    "Dataset": ds,
                    "Protocol": proto,
                    "Seed": r.get("seed", cfg.get("seed", 42)),
                    "SeqLen (N)": dcfg.get("seq_len"),
                    "PosEnc": mcfg.get("use_pos_encoding", True),
                    "Head": mcfg.get("head_type", "softmax"),
                    "Params": r.get("params", {}).get("trainable"),
                    "Rank-1 (%)": _fmt(cs.get("rank1_percent"), 2),
                    "Verif EER (%)": _fmt(ver.get("eer_percent"), 2),
                }
            )

        if oset.get("subject_disjoint"):
            open_set_rows.append(
                {
                    "Run": r.get("run_name"),
                    "Dataset": ds,
                    "Seed": r.get("seed", cfg.get("seed", 42)),
                    "Model": r.get("model_name"),
                    "Known": oset.get("n_known_subjects"),
                    "ValUnk": oset.get("n_val_unknown_subjects"),
                    "TestUnk": oset.get("n_test_unknown_subjects"),
                    "Open-Set EER (%)": _fmt(oset.get("eer_percent"), 2),
                    "AUROC": _fmt(oset.get("auroc"), 4),
                    "DIR@Cal (%)": _fmt(100.0 * oset.get("detection_and_identification_rate", 0.0), 2),
                    "OpenSet F1": _fmt(oset.get("open_set_f1"), 4),
                    "Unk FAR (%)": _fmt(100.0 * oset.get("unknown_false_accept_rate", 0.0), 2),
                }
            )

        drift = r.get("drift", {})
        base_row = {
            "Run": r.get("run_name"),
            "Dataset": ds,
            "Protocol": proto,
            "Model": r.get("model_name"),
            "Clean Rank-1 (%)": _fmt(cs.get("rank1_percent"), 2),
            "Clean EER (%)": _fmt(ver.get("eer_percent"), 2),
        }
        for k_d, blk in drift.get("real_sessions", {}).items():
            base_row[f"Real:{k_d} R1%"] = _fmt(blk.get("rank1_percent"), 2)
        for k_d, blk in drift.get("simulated_perturbations", {}).items():
            base_row[f"Sim:{k_d} R1%"] = _fmt(blk.get("rank1_percent"), 2)
        drift_rows.append(base_row)

    # Multi-seed summary + significance vs CNN-Only / CNN-Param-Matched
    ms_rows = []
    # Map (ds, proto, model_name) -> seed -> run
    by_seed_lookup: Dict[tuple, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for key, rlist in grouped.items():
        ds, proto, mname, head, pos, seq_n = key
        for r in rlist:
            seed = int(r.get("seed", r.get("config", {}).get("seed", 42)))
            by_seed_lookup[(ds, proto, mname, head, pos, seq_n)][seed] = r

    for key, rlist in sorted(grouped.items()):
        ds, proto, mname, head, pos, seq_n = key
        r1_s = _mean_sd_ci([r["closed_set"]["rank1_percent"] for r in rlist])
        eer_s = _mean_sd_ci([r["verification"]["eer_percent"] for r in rlist])
        os_vals = [r["open_set"]["eer_percent"] for r in rlist if r.get("open_set", {}).get("subject_disjoint") and r["open_set"].get("eer_percent") is not None]
        os_s = _mean_sd_ci(os_vals)
        md_vals = [r["drift"]["real_sessions"]["multi_day_recordings"]["rank1_percent"] for r in rlist if "multi_day_recordings" in r.get("drift", {}).get("real_sessions", {})]
        md_s = _mean_sd_ci(md_vals)

        # Paired t-test vs cnn_only and cnn_param_matched on matching seeds
        p_vs_cnn = None
        p_vs_matched = None
        cur_map = by_seed_lookup[key]
        for ref_name, setter in [("cnn_only", "cnn"), ("cnn_param_matched", "matched")]:
            ref_key = (ds, proto, ref_name, "softmax", True, seq_n)
            ref_map = by_seed_lookup.get(ref_key, {})
            common = sorted(set(cur_map.keys()) & set(ref_map.keys()))
            if len(common) >= 2 and mname != ref_name:
                a_vals = [cur_map[s]["closed_set"]["rank1_percent"] for s in common]
                b_vals = [ref_map[s]["closed_set"]["rank1_percent"] for s in common]
                res_p = _paired_test(a_vals, b_vals)["t_p"]
                if setter == "cnn":
                    p_vs_cnn = res_p
                else:
                    p_vs_matched = res_p

        def _fmt_ms(s: Dict[str, Any]) -> str:
            if s["mean"] is None:
                return "N/A"
            if s["n"] == 1:
                return f"{s['mean']:.2f}"
            ci_str = f" (95% CI ±{s['ci95']:.2f})" if s["ci95"] is not None else ""
            return f"{s['mean']:.2f} ± {s['sd']:.2f}{ci_str}"

        ms_rows.append(
            {
                "Dataset": ds,
                "Protocol": proto,
                "Model": f"{mname} ({head}, pos={pos})",
                "Seeds (n)": r1_s["n"],
                "Params": rlist[0].get("params", {}).get("trainable"),
                "Rank-1 (%) Mean±SD": _fmt_ms(r1_s),
                "Verif EER (%) Mean±SD": _fmt_ms(eer_s),
                "Multi-Day R1 (%)": _fmt_ms(md_s),
                "Open-Set EER (%)": _fmt_ms(os_s),
                "p vs cnn_only": _fmt(p_vs_cnn, 4) if p_vs_cnn is not None else "N/A",
                "p vs param_matched": _fmt(p_vs_matched, 4) if p_vs_matched is not None else "N/A",
            }
        )

    save_df_csv_md(pd.DataFrame(comp_rows), tables_dir / "baseline_comparison.csv", tables_dir / "baseline_comparison.md", "All Run Results")
    save_df_csv_md(pd.DataFrame(ms_rows), tables_dir / "multiseed_summary.csv", tables_dir / "multiseed_summary.md", "Multi-Seed Statistical Summary (Mean ± SD, 95% CI, Paired t-test)")
    save_df_csv_md(pd.DataFrame(ablation_rows), tables_dir / "ablation_study.csv", tables_dir / "ablation_study.md", "CNN-Transformer Ablation Study")
    save_df_csv_md(pd.DataFrame(open_set_rows), tables_dir / "open_set_results.csv", tables_dir / "open_set_results.md", "Subject-Disjoint Open-Set Recognition Results")
    save_df_csv_md(pd.DataFrame(drift_rows), tables_dir / "drift_robustness.csv", tables_dir / "drift_robustness.md", "Temporal Drift Robustness (Real Session Gap vs Simulated Perturbations)")

    # Continuous Authentication Benchmark Table
    ca_path = runs_dir / "continuous_auth_benchmark.json"
    if ca_path.exists():
        ca_data = json.loads(ca_path.read_text(encoding="utf-8"))
        ca_rows = []
        for blk in ca_data.get("results", []):
            ca_rows.append(
                {
                    "EMA Alpha": blk["ema_alpha"],
                    "Threshold": _fmt(blk["threshold"], 3),
                    "Subjects (N)": blk["n_subjects_evaluated"],
                    "Genuine Auth (%)": f"{_fmt(blk['genuine_authenticated_percent']['mean'])} ± {_fmt(blk['genuine_authenticated_percent']['std'])}",
                    "Genuine False Lock (%)": f"{_fmt(blk['genuine_false_lock_percent']['mean'])} ± {_fmt(blk['genuine_false_lock_percent']['std'])}",
                    "Intruder Lock Rate (%)": _fmt(blk["intruder_lock_rate_percent"]),
                    "Time-to-Flag (s)": f"{_fmt(blk['time_to_flag_sec']['mean'])} ± {_fmt(blk['time_to_flag_sec']['std'])} (p95={_fmt(blk['time_to_flag_sec']['p95'])})",
                    "Time-to-Lock (s)": f"{_fmt(blk['time_to_lock_sec']['mean'])} ± {_fmt(blk['time_to_lock_sec']['std'])} (p95={_fmt(blk['time_to_lock_sec']['p95'])})",
                    "Post-Takeover Accept (%)": _fmt(blk["post_takeover_false_accept_percent"]["mean"]),
                }
            )
        save_df_csv_md(pd.DataFrame(ca_rows), tables_dir / "continuous_auth_benchmark.csv", tables_dir / "continuous_auth_benchmark.md", "Continuous Authentication & Intruder Takeover Quantification")


def build_figures(runs: List[Dict[str, Any]], runs_dir: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not runs:
        return

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Plot representative run per (dataset, protocol, model) for clean ROC/DET curves
    seen_labels = set()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    for r in runs:
        key_lbl = f"{r.get('dataset','ecgiddb')}_{r.get('protocol','cross_session')}_{r.get('model_name')}"
        if key_lbl in seen_labels:
            continue
        seen_labels.add(key_lbl)
        ver = r.get("verification", {})
        roc = ver.get("roc", {})
        det = ver.get("det", {})
        lbl = f"{key_lbl} (EER={ver.get('eer_percent', 0):.2f}%)"
        if roc.get("fpr") and roc.get("tpr"):
            ax1.plot(roc["fpr"], roc["tpr"], linewidth=1.6, label=lbl)
        if det.get("fpr") and det.get("fnr"):
            ax2.plot(np.array(det["fpr"]) * 100.0, np.array(det["fnr"]) * 100.0, linewidth=1.6, label=lbl)

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax1.set_title("Verification ROC Curves")
    ax1.set_xlabel("False Acceptance Rate (FAR)")
    ax1.set_ylabel("True Acceptance Rate (1 - FRR)")
    ax1.legend(fontsize=6.5, loc="lower right")

    ax2.plot([0, 100], [0, 100], "k--", alpha=0.5, label="EER line")
    ax2.set_title("Detection Error Tradeoff (DET)")
    ax2.set_xlabel("False Acceptance Rate (%)")
    ax2.set_ylabel("False Rejection Rate (%)")
    ax2.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_det_curves.png", dpi=300)
    plt.close(fig)

    # Bar chart from multi-seed or single-seed runs
    grouped_bars = defaultdict(list)
    for r in runs:
        lbl = f"{r.get('dataset','ecg')}/{r.get('protocol','cs')}/{r.get('model_name')}"
        grouped_bars[lbl].append(r)

    names = sorted(grouped_bars.keys())
    r1_means = [np.mean([x["closed_set"]["rank1_percent"] for x in grouped_bars[n]]) for n in names]
    r1_stds = [np.std([x["closed_set"]["rank1_percent"] for x in grouped_bars[n]], ddof=1) if len(grouped_bars[n]) > 1 else 0.0 for n in names]
    eer_means = [np.mean([x["verification"]["eer_percent"] for x in grouped_bars[n]]) for n in names]
    eer_stds = [np.std([x["verification"]["eer_percent"] for x in grouped_bars[n]], ddof=1) if len(grouped_bars[n]) > 1 else 0.0 for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.1), 4.6), dpi=300)
    w = 0.36
    ax.bar(x - w / 2, r1_means, yerr=r1_stds, capsize=3, width=w, label="Rank-1 Accuracy (%)", color="#1f77b4")
    ax.bar(x + w / 2, eer_means, yerr=eer_stds, capsize=3, width=w, label="Verification EER (%)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Rank-1 Accuracy vs Verification EER (Mean ± SD)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "accuracy_eer_bars.png", dpi=300)
    plt.close(fig)

    # Drift robustness plot
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    conds = ["Clean", "Sim:awgn_snr_20dB", "Sim:awgn_snr_15dB", "Sim:awgn_snr_10dB", "Sim:baseline_wander", "Sim:hr_scale_0.9", "Sim:hr_scale_1.1"]
    plotted = set()
    for r in runs:
        tag = f"{r.get('dataset','ecg')}_{r.get('protocol','cs')}_{r.get('model_name')}"
        if tag in plotted:
            continue
        plotted.add(tag)
        sim = r.get("drift", {}).get("simulated_perturbations", {})
        valid_x, valid_y = [0], [r.get("closed_set", {}).get("rank1_percent", np.nan)]
        for idx, c in enumerate(conds[1:], start=1):
            key = c.replace("Sim:", "")
            if key in sim:
                valid_x.append(idx)
                valid_y.append(sim[key]["rank1_percent"])
        ax.plot(valid_x, valid_y, marker="o", linewidth=1.6, label=tag)

    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Rank-1 Accuracy (%)")
    ax.set_title("Robustness Under Controlled Perturbations (Simulated Drift)")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "drift_robustness.png", dpi=300)
    plt.close(fig)

    # t-SNE + attention map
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
            seq0 = viz["sample_sequences"][0]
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
                attn = viz["sample_attn"][0].mean(axis=0)
                ax_a = axes[1]
                im = ax_a.imshow(attn, cmap="viridis", vmin=0.0)
                ax_a.set_title("Transformer Inter-Beat Self-Attention Map")
                ax_a.set_xlabel("Key Beat Position")
                ax_a.set_ylabel("Query Beat Position")
                fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)

            fig.tight_layout()
            fig.savefig(fig_dir / "example_beats_and_attention.png", dpi=300)
            plt.close(fig)

    # Continuous auth latency tradeoff figure
    ca_path = runs_dir / "continuous_auth_benchmark.json"
    if ca_path.exists():
        ca_data = json.loads(ca_path.read_text(encoding="utf-8"))
        res_list = ca_data.get("results", [])
        if res_list:
            alphas = [r["ema_alpha"] for r in res_list]
            ttl = [r["time_to_lock_sec"]["mean"] or 0.0 for r in res_list]
            flr = [r["genuine_false_lock_percent"]["mean"] or 0.0 for r in res_list]
            fig, ax1 = plt.subplots(figsize=(6.5, 4.2), dpi=300)
            ax1.plot(alphas, ttl, "o-", color="#d62728", linewidth=2, label="Mean Time-to-Lock (s)")
            ax1.set_xlabel("EMA Smoothing Factor (alpha)")
            ax1.set_ylabel("Time-to-Lock After Takeover (s)", color="#d62728")
            ax2 = ax1.twinx()
            ax2.plot(alphas, flr, "s--", color="#1f77b4", linewidth=2, label="Genuine False Lock Rate (%)")
            ax2.set_ylabel("Genuine False Lock Rate (%)", color="#1f77b4")
            ax1.set_title("Continuous Auth Security vs Usability Tradeoff")
            fig.tight_layout()
            fig.savefig(fig_dir / "continuous_auth_tradeoff.png", dpi=300)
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

    build_tables(runs, args.tables_dir, args.runs_dir)
    build_figures(runs, args.runs_dir, args.figures_dir)
    print(f"[make_tables] Processed {len(runs)} run JSON(s) -> {args.tables_dir} and {args.figures_dir}")


if __name__ == "__main__":
    main()
