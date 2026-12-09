"""Generate publication-ready CSV/Markdown tables, Holm-corrected statistics, and 300 dpi figures.

Reads ONLY verified run JSONs in `results/runs/`; never fabricates numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.stats import (
    decompose_partition_seed_variance,
    holm_bonferroni,
    paired_seed_test,
    subject_cluster_bootstrap_ci,
    weighted_subject_cluster_bootstrap_ci,
)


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


def _mean_sd_str(vals: List[float], digits: int = 2) -> str:
    arr = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return "N/A"
    if arr.size == 1:
        return f"{arr[0]:.{digits}f}"
    return f"{np.mean(arr):.{digits}f} ± {np.std(arr, ddof=1):.{digits}f}"


def _cluster_ci_for_runs(rlist: List[Dict[str, Any]]) -> str:
    """Compute subject-level cluster bootstrap 95% CI matching micro-averaged Rank-1."""
    sub_counts: Dict[str, List[int]] = {}
    for r in rlist:
        cs = r.get("closed_set", {})
        if cs.get("per_subject_counts"):
            for sub, pair in cs["per_subject_counts"].items():
                cur = sub_counts.setdefault(sub, [0, 0])
                cur[0] += int(pair[0])
                cur[1] += int(pair[1])
    if sub_counts:
        ci = weighted_subject_cluster_bootstrap_ci(
            {s: (v[0], v[1]) for s, v in sub_counts.items()}, n_boot=1000, seed=42
        )
        if ci["ci_low"] is not None:
            return f"[{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]"

    # Fallback to macro per-subject accuracy when older JSONs lack per_subject_counts
    per_sub_scores: Dict[str, List[float]] = defaultdict(list)
    for r in rlist:
        ps = r.get("closed_set", {}).get("per_subject_acc", {})
        for sub, acc in ps.items():
            per_sub_scores[sub].append(float(acc) * 100.0)
    if not per_sub_scores:
        return "N/A"
    sub_means = {sub: float(np.mean(vals)) for sub, vals in per_sub_scores.items()}
    ci = subject_cluster_bootstrap_ci(sub_means, n_boot=1000, seed=42)
    if ci["ci_low"] is None:
        return "N/A"
    return f"[{ci['ci_low']:.2f}, {ci['ci_high']:.2f}] (macro)"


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


def build_tables(runs: List[Dict[str, Any]], tables_dir: Path, runs_dir: Path) -> None:
    comp_rows = []
    ablation_rows = []
    drift_rows = []
    open_set_rows = []
    fusion_grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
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
        seq_n = int(dcfg.get("seq_len", 5))
        head = mcfg.get("head_type", "softmax")
        pos = bool(mcfg.get("use_pos_encoding", True))

        key = (ds, proto, r.get("model_name"), head, pos, seq_n)
        grouped[key].append(r)
        if ver.get("score_fusion"):
            fusion_grouped[(ds, proto, r.get("model_name"), seq_n)].append(r)

        comp_rows.append(
            {
                "Run": r.get("run_name", Path(r["_json_path"]).stem),
                "Dataset": ds,
                "Protocol": proto,
                "Seed": r.get("seed", cfg.get("seed", 42)),
                "Model": r.get("model_name"),
                "SeqLen": seq_n,
                "Params": r.get("params", {}).get("trainable"),
                "Epoch (s)": _fmt(r.get("mean_epoch_time_sec"), 2),
                "Latency (ms/seq)": _fmt(lat.get("ms_per_sequence"), 2),
                "Rank-1 (%)": _fmt(cs.get("rank1_percent"), 2),
                "Verif EER (%)": _fmt(ver.get("eer_percent"), 2),
                "Open-Set EER (%)": (
                    _fmt(oset.get("eer_percent"), 2) if oset.get("subject_disjoint") else "N/A"
                ),
            }
        )

        if r.get("model_name") == "cnn_transformer":
            ablation_rows.append(
                {
                    "Run": r.get("run_name"),
                    "Dataset": ds,
                    "Protocol": proto,
                    "Seed": r.get("seed", cfg.get("seed", 42)),
                    "SeqLen (N)": seq_n,
                    "PosEnc": pos,
                    "Head": head,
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
                    "Fold": oset.get("fold"),
                    "Seed": r.get("seed", cfg.get("seed", 42)),
                    "Model": r.get("model_name"),
                    "Known": oset.get("n_known_subjects"),
                    "ValUnk": oset.get("n_val_unknown_subjects"),
                    "TestUnk": oset.get("n_test_unknown_subjects"),
                    "Open-Set EER (%)": _fmt(oset.get("eer_percent"), 2),
                    "AUROC": _fmt(oset.get("auroc"), 4),
                    "DIR@Cal (%)": _fmt(100.0 * oset.get("detection_and_identification_rate", 0.0), 2),
                    "OpenSet F1": _fmt(oset.get("open_set_f1"), 4),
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

    # Multi-seed summary with subject cluster bootstrap 95% CI & Holm-Bonferroni corrected p-values
    by_seed_lookup: Dict[tuple, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for key, rlist in grouped.items():
        for r in rlist:
            seed = int(r.get("seed", r.get("config", {}).get("seed", 42)))
            by_seed_lookup[key][seed] = r

    ms_raw_rows = []
    primary_p_entries: List[tuple[int, str, float | None]] = []

    for key, rlist in sorted(grouped.items()):
        ds, proto, mname, head, pos, seq_n = key
        r1_vals = [r["closed_set"]["rank1_percent"] for r in rlist]
        eer_vals = [r["verification"]["eer_percent"] for r in rlist]
        md_vals = [
            r["drift"]["real_sessions"]["multi_day_recordings"]["rank1_percent"]
            for r in rlist
            if "multi_day_recordings" in r.get("drift", {}).get("real_sessions", {})
        ]
        os_vals = [
            r["open_set"]["eer_percent"]
            for r in rlist
            if r.get("open_set", {}).get("subject_disjoint") and r["open_set"].get("eer_percent") is not None
        ]

        ref_key = (ds, proto, "cnn_param_matched", "softmax", True, seq_n)
        cur_map = by_seed_lookup[key]
        ref_map = by_seed_lookup.get(ref_key, {})
        common = sorted(set(cur_map.keys()) & set(ref_map.keys()))

        p_r1 = None
        p_eer = None
        if len(common) >= 2 and mname != "cnn_param_matched":
            p_r1 = paired_seed_test(
                [cur_map[s]["closed_set"]["rank1_percent"] for s in common],
                [ref_map[s]["closed_set"]["rank1_percent"] for s in common],
            )["t_p"]
            p_eer = paired_seed_test(
                [cur_map[s]["verification"]["eer_percent"] for s in common],
                [ref_map[s]["verification"]["eer_percent"] for s in common],
            )["t_p"]

        is_primary = (
            ds == "ecgiddb"
            and proto == "cross_session"
            and mname == "cnn_transformer"
            and head == "softmax"
            and pos is True
        )
        row_idx = len(ms_raw_rows)
        if is_primary:
            primary_p_entries.append((row_idx, "r1", p_r1))
            primary_p_entries.append((row_idx, "eer", p_eer))

        ms_raw_rows.append(
            {
                "Dataset": ds,
                "Protocol": proto,
                "Model": f"{mname} (N={seq_n}, {head}, pos={pos})",
                "Seeds (n)": len(rlist),
                "Params": rlist[0].get("params", {}).get("trainable"),
                "Rank-1 (%) Mean±SD": _mean_sd_str(r1_vals),
                "Rank-1 Subject 95% CI": _cluster_ci_for_runs(rlist),
                "Verif EER (%) Mean±SD": _mean_sd_str(eer_vals),
                "Multi-Day R1 (%)": _mean_sd_str(md_vals),
                "Open-Set EER (%)": _mean_sd_str(os_vals),
                "is_primary": is_primary,
                "raw_p_r1": p_r1,
                "raw_p_eer": p_eer,
            }
        )

    # Primary Holm family = {hybrid vs param_matched on Rank-1, hybrid vs param_matched on EER} (m=2)
    holm_primary_vals = holm_bonferroni([e[2] for e in primary_p_entries])
    primary_adj_map = {(e[0], e[1]): adj for e, adj in zip(primary_p_entries, holm_primary_vals)}

    ms_rows = []
    for idx, row in enumerate(ms_raw_rows):
        is_prim = row["is_primary"]
        raw_r1, raw_eer = row["raw_p_r1"], row["raw_p_eer"]
        row_out = {k: v for k, v in row.items() if k not in ("is_primary", "raw_p_r1", "raw_p_eer")}
        if is_prim:
            row_out["Comparison Scope"] = "Primary (Holm m=2)"
            row_out["R1 vs matched p"] = f"p_holm={_fmt(primary_adj_map.get((idx, 'r1')), 4)}"
            row_out["EER vs matched p"] = f"p_holm={_fmt(primary_adj_map.get((idx, 'eer')), 4)}"
        else:
            row_out["Comparison Scope"] = (
                "Reference" if "cnn_param_matched" in row["Model"] else "Exploratory"
            )
            row_out["R1 vs matched p"] = f"Exploratory p={_fmt(raw_r1, 4)}" if raw_r1 is not None else "N/A"
            row_out["EER vs matched p"] = (
                f"Exploratory p={_fmt(raw_eer, 4)}" if raw_eer is not None else "N/A"
            )
        ms_rows.append(row_out)

    # Multi-sequence score fusion table (k = 1, 3, 5, 10)
    fusion_rows = []
    for (ds, proto, mname, seq_n), rlist in sorted(fusion_grouped.items()):
        row = {"Dataset": ds, "Protocol": proto, "Model": f"{mname} (N={seq_n})", "Runs": len(rlist)}
        for k in (1, 3, 5, 10):
            vals = [
                r["verification"]["score_fusion"][f"k{k}"]["eer_percent"]
                for r in rlist
                if f"k{k}" in r["verification"].get("score_fusion", {})
            ]
            row[f"k={k} EER (%)"] = _mean_sd_str(vals)
        fusion_rows.append(row)

    # Open-set partition vs seed variance decomposition table
    os_var_rows = []
    os_by_model: Dict[tuple, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        oset = r.get("open_set", {})
        if oset.get("subject_disjoint") and oset.get("eer_percent") is not None:
            fold = oset.get("fold")
            fold_idx = int(fold) if fold is not None else int(r.get("seed", 42))
            ds = r.get("dataset", "ecgiddb")
            os_by_model[(ds, r.get("model_name"))][fold_idx].append(float(oset["eer_percent"]))

    for (ds, mname), part_map in sorted(os_by_model.items()):
        dec = decompose_partition_seed_variance(part_map)
        os_var_rows.append(
            {
                "Dataset": ds,
                "Model": mname,
                "Partitions": dec["n_partitions"],
                "Total Runs": dec["n_runs"],
                "Open-Set EER Mean (%)": _fmt(dec["grand_mean"], 2),
                "Partition SD (%)": _fmt(dec["partition_sd"], 2),
                "Seed SD (%)": _fmt(dec["seed_sd"], 2),
            }
        )

    save_df_csv_md(
        pd.DataFrame(comp_rows),
        tables_dir / "baseline_comparison.csv",
        tables_dir / "baseline_comparison.md",
        "All Run Results",
    )
    save_df_csv_md(
        pd.DataFrame(ms_rows),
        tables_dir / "multiseed_summary.csv",
        tables_dir / "multiseed_summary.md",
        "Multi-Seed Statistical Summary (Cluster Bootstrap 95% CIs & Holm-Corrected p-values)",
    )
    save_df_csv_md(
        pd.DataFrame(fusion_rows),
        tables_dir / "score_fusion.csv",
        tables_dir / "score_fusion.md",
        "Multi-Sequence Score Fusion EER (k = 1, 3, 5, 10)",
    )
    save_df_csv_md(
        pd.DataFrame(ablation_rows),
        tables_dir / "ablation_study.csv",
        tables_dir / "ablation_study.md",
        "CNN-Transformer Ablation Study",
    )
    save_df_csv_md(
        pd.DataFrame(open_set_rows),
        tables_dir / "open_set_results.csv",
        tables_dir / "open_set_results.md",
        "Subject-Disjoint Open-Set Per-Run Results",
    )
    save_df_csv_md(
        pd.DataFrame(os_var_rows),
        tables_dir / "open_set_variance.csv",
        tables_dir / "open_set_variance.md",
        "Open-Set Variance Decomposition (Partition SD vs Seed SD)",
    )
    save_df_csv_md(
        pd.DataFrame(drift_rows),
        tables_dir / "drift_robustness.csv",
        tables_dir / "drift_robustness.md",
        "Temporal Drift Robustness (Real Session Gap vs Simulated Perturbations)",
    )

    # Continuous Authentication Benchmark Table (rec_1 cal -> rec_2+ eval across seeds)
    ca_path = runs_dir / "continuous_auth_benchmark.json"
    if ca_path.exists():
        ca_data = json.loads(ca_path.read_text(encoding="utf-8"))
        ca_rows = []
        for blk in ca_data.get("results", []):
            thr_blk = blk.get("calibrated_threshold_rec1", {})
            thr_val = thr_blk.get("mean") if isinstance(thr_blk, dict) else blk.get("threshold")
            ga_ci = blk.get("genuine_authenticated_subject_95ci", {})
            fl_ci = blk.get("genuine_false_lock_subject_95ci", {})
            ttl_ci = blk.get("time_to_lock_subject_95ci", {})
            ca_rows.append(
                {
                    "EMA Alpha": blk["ema_alpha"],
                    "Seeds": blk.get("n_seeds", 1),
                    "Rec1 Threshold": _fmt(thr_val, 3),
                    "Subjects (n)": f"n={blk['n_subjects_evaluated']}",
                    "Genuine Auth (%)": f"{_fmt(blk['genuine_authenticated_percent']['mean'])} ± {_fmt(blk['genuine_authenticated_percent']['std'])}",
                    "Gen Auth Subj 95% CI": (
                        f"[{_fmt(ga_ci.get('ci_low'))}, {_fmt(ga_ci.get('ci_high'))}]"
                        if ga_ci.get("ci_low") is not None
                        else "N/A"
                    ),
                    "False Lock (%)": f"{_fmt(blk['genuine_false_lock_percent']['mean'])} ± {_fmt(blk['genuine_false_lock_percent']['std'])}",
                    "False Lock Subj 95% CI": (
                        f"[{_fmt(fl_ci.get('ci_low'))}, {_fmt(fl_ci.get('ci_high'))}]"
                        if fl_ci.get("ci_low") is not None
                        else "N/A"
                    ),
                    "Intruder Lock Rate (%)": f"{_fmt(blk['intruder_lock_rate_percent']['mean'])} ± {_fmt(blk['intruder_lock_rate_percent']['std'])}",
                    "Time-to-Lock (s)": f"{_fmt(blk['time_to_lock_sec']['mean'])} ± {_fmt(blk['time_to_lock_sec']['std'])}",
                    "TTL Subj 95% CI": (
                        f"[{_fmt(ttl_ci.get('ci_low'))}, {_fmt(ttl_ci.get('ci_high'))}]"
                        if ttl_ci.get("ci_low") is not None
                        else "N/A"
                    ),
                }
            )
        save_df_csv_md(
            pd.DataFrame(ca_rows),
            tables_dir / "continuous_auth_benchmark.csv",
            tables_dir / "continuous_auth_benchmark.md",
            "Continuous Authentication (n=41 multi-visit subjects; rec_0 enroll, rec_1 cal, rec_2+ test)",
        )


def build_figures(runs: List[Dict[str, Any]], runs_dir: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not runs:
        return

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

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

    grouped_bars = defaultdict(list)
    for r in runs:
        lbl = f"{r.get('dataset','ecg')}/{r.get('protocol','cs')}/{r.get('model_name')}"
        grouped_bars[lbl].append(r)

    names = sorted(grouped_bars.keys())
    r1_means = [np.mean([x["closed_set"]["rank1_percent"] for x in grouped_bars[n]]) for n in names]
    r1_stds = [
        (
            np.std([x["closed_set"]["rank1_percent"] for x in grouped_bars[n]], ddof=1)
            if len(grouped_bars[n]) > 1
            else 0.0
        )
        for n in names
    ]
    eer_means = [np.mean([x["verification"]["eer_percent"] for x in grouped_bars[n]]) for n in names]
    eer_stds = [
        (
            np.std([x["verification"]["eer_percent"] for x in grouped_bars[n]], ddof=1)
            if len(grouped_bars[n]) > 1
            else 0.0
        )
        for n in names
    ]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.1), 4.6), dpi=300)
    w = 0.36
    ax.bar(
        x - w / 2, r1_means, yerr=r1_stds, capsize=3, width=w, label="Rank-1 Accuracy (%)", color="#1f77b4"
    )
    ax.bar(
        x + w / 2, eer_means, yerr=eer_stds, capsize=3, width=w, label="Verification EER (%)", color="#d62728"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Rank-1 Accuracy vs Verification EER (Mean ± SD)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "accuracy_eer_bars.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    conds = [
        "Clean",
        "Sim:awgn_snr_20dB",
        "Sim:awgn_snr_15dB",
        "Sim:awgn_snr_10dB",
        "Sim:baseline_wander",
        "Sim:hr_scale_0.9",
        "Sim:hr_scale_1.1",
    ]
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
            ax1.set_title("Continuous Auth Security vs Usability Tradeoff (rec_2+)")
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
