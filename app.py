"""Streamlit Continuous ECG Biometric Authentication Dashboard (Part B).

Run in demo mode (bundled sample + small pretrained checkpoint):
    streamlit run app.py -- --demo

Note: This dashboard replays recorded ECG files (bundled PhysioNet sample or uploaded
CSV/WFDB) to demonstrate continuous biometric authentication. It does NOT connect to
live clinical hardware.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.continuous_auth import ContinuousAuthenticator
from src.models import build_model
from src.preprocess import resample_signal


def parse_cli_flags() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--demo", action="store_true", help="Preload bundled demo sample & checkpoint.")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


def discover_checkpoints() -> list[Path]:
    candidates = []
    demo_ckpt = Path("assets/demo_checkpoint.pt")
    if demo_ckpt.exists():
        candidates.append(demo_ckpt)
    for p in sorted(Path("results/checkpoints").glob("*/best_checkpoint.pt")):
        candidates.append(p)
    return candidates


def load_eer_threshold_from_runs() -> float:
    runs = (
        sorted(Path("results/runs").glob("ecgiddb_cross_session_cnn_transformer*.json"))
        or sorted(Path("results/runs").glob("*cnn_transformer*.json"))
        or sorted(Path("results/runs").glob("*.json"))
    )
    if runs:
        try:
            data = json.loads(runs[0].read_text(encoding="utf-8"))
            thr = data.get("verification", {}).get("eer_threshold")
            if thr is not None:
                return float(thr)
        except Exception:
            pass
    return 0.60


@st.cache_resource
def load_auth_model(ckpt_path_str: str) -> Tuple[torch.nn.Module, Dict[str, Any], Dict[int, str]]:
    ckpt = torch.load(ckpt_path_str, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    extra = ckpt.get("extra", {})
    id_to_sub = ckpt.get("id_to_sub") or extra.get("id_to_sub") or {}
    id_to_sub = {int(k): str(v) for k, v in id_to_sub.items()}
    num_classes = int(ckpt.get("num_classes") or max(1, len(id_to_sub)))
    model = build_model(cfg, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg, id_to_sub


def load_bundled_demo_signals() -> Optional[Dict[str, Any]]:
    demo_npz = Path("data/sample_demo/demo_ecg.npz")
    if not demo_npz.exists():
        return None
    d = np.load(demo_npz, allow_pickle=False)
    return {
        "fs": float(d["fs"]),
        "enroll_signal": d["enroll_signal"].astype(np.float32),
        "genuine_probe": d["genuine_probe"].astype(np.float32),
        "intruder_probe": d["intruder_probe"].astype(np.float32),
        "genuine_subject": str(d["genuine_subject"]),
        "intruder_subject": str(d["intruder_subject"]),
    }


def read_uploaded_csv(uploaded_file) -> Tuple[np.ndarray, float]:
    df = pd.read_csv(uploaded_file)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError("Uploaded CSV must contain at least one numeric ECG column.")
    col = "ecg" if "ecg" in df.columns else num_cols[-1]
    sig = df[col].to_numpy(dtype=np.float32)
    return sig, 250.0


def main() -> None:
    cli_args = parse_cli_flags()
    st.set_page_config(page_title="BT0269 Continuous ECG Biometrics", layout="wide")

    st.title("Continuous ECG Biometric Authentication (BT0269)")
    st.caption(
        "Spatio-Temporal CNN-Transformer | Guide: Mr. Ankit Verma | "
        "Academic Prototype: replays recorded PhysioNet/CSV ECG data (not a live hardware sensor or medical device)."
    )

    ckpts = discover_checkpoints()
    if not ckpts:
        st.error(
            "No model checkpoints found (`assets/demo_checkpoint.pt` or `results/checkpoints/*/best_checkpoint.pt`). Run training first."
        )
        return

    with st.sidebar:
        st.header("System Controls")
        ckpt_choice = st.selectbox("Model Checkpoint", ckpts, format_func=lambda p: str(p))
        default_thr = load_eer_threshold_from_runs()
        threshold = st.slider(
            "Verification Threshold (from Val/EER)", 0.0, 0.99, float(round(default_thr, 2)), 0.01
        )
        uncertain_margin = st.slider("Uncertain Band Margin", 0.02, 0.25, 0.08, 0.01)
        ema_alpha = st.slider("EMA Smoothing Alpha", 0.10, 0.90, 0.35, 0.05)
        window_sec = st.slider("Sliding Window (sec)", 4.0, 12.0, 6.0, 1.0)
        step_sec = st.slider("Update Step (sec)", 0.5, 2.0, 1.0, 0.5)

        source_options = ["Bundled Demo Recording", "Upload CSV Signal"]
        default_idx = 0 if cli_args.demo or Path("data/sample_demo/demo_ecg.npz").exists() else 1
        stream_mode = st.radio("Signal Source", source_options, index=default_idx)
        simulate_intruder = st.checkbox("Simulate Intruder Takeover", value=True)

    model, cfg, id_to_sub = load_auth_model(str(ckpt_choice))
    dcfg = cfg["data"]
    auth = ContinuousAuthenticator(
        model=model,
        seq_len=int(dcfg["seq_len"]),
        target_fs=float(dcfg["target_fs"]),
        bandpass_low=float(dcfg["bandpass_low"]),
        bandpass_high=float(dcfg["bandpass_high"]),
        notch_freq=dcfg.get("notch_freq"),
        beat_before_ms=float(dcfg["beat_before_ms"]),
        beat_after_ms=float(dcfg["beat_after_ms"]),
        threshold=threshold,
        uncertain_margin=uncertain_margin,
        ema_alpha=ema_alpha,
        id_to_sub=id_to_sub,
    )

    demo_data = load_bundled_demo_signals()

    # --- STEP 1: ENROLLMENT ---
    st.subheader("1. User Enrollment")
    enroll_sig, enroll_fs, enroll_name = None, 250.0, "User_A"

    if stream_mode == "Bundled Demo Recording":
        if demo_data is None:
            st.error("Bundled demo file `data/sample_demo/demo_ecg.npz` not found.")
            return
        enroll_sig = demo_data["enroll_signal"]
        enroll_fs = demo_data["fs"]
        enroll_name = demo_data["genuine_subject"]
        st.info(
            f"Demo Mode: Enrolling **{enroll_name}** from bundled Session 1 ECG ({len(enroll_sig)/enroll_fs:.1f} s @ {enroll_fs:.0f} Hz)."
        )
    else:
        up_enr = st.file_uploader("Upload Enrollment ECG CSV", type=["csv"], key="enroll_csv")
        csv_fs = st.number_input("CSV Sampling Rate (Hz)", min_value=50.0, max_value=2000.0, value=250.0)
        enroll_name = st.text_input("Subject Label", value="Custom_User")
        if up_enr is not None:
            enroll_sig, _ = read_uploaded_csv(up_enr)
            enroll_fs = float(csv_fs)

    if enroll_sig is None:
        st.warning("Upload an enrollment ECG CSV or switch to Bundled Demo Recording.")
        return

    try:
        enroll_info = auth.enroll(enroll_sig, orig_fs=enroll_fs, subject_name=enroll_name)
    except Exception as exc:
        st.error(f"Enrollment error: {exc}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Enrolled Subject", enroll_info["subject"])
    c2.metric("Valid Heartbeats Used", enroll_info["kept_beats"])
    c3.metric("Target Threshold", f"{threshold:.2f}")

    # --- STEP 2: CONTINUOUS STREAM VERIFICATION ---
    st.subheader("2. Continuous Stream Replay & Trust-Score Timeline")

    if stream_mode == "Bundled Demo Recording":
        if simulate_intruder:
            stream_res = auth.simulate_intruder_takeover(
                demo_data["genuine_probe"],
                demo_data["intruder_probe"],
                orig_fs=demo_data["fs"],
                window_sec=window_sec,
                step_sec=step_sec,
            )
            st.warning(
                f"Simulated Intruder Takeover active: **{demo_data['genuine_subject']}** (Session 2) -> "
                f"**{demo_data['intruder_subject']}** switches in at **t = {stream_res['switch_sec']} s**."
            )
        else:
            stream_res = auth.evaluate_stream(
                demo_data["genuine_probe"],
                orig_fs=demo_data["fs"],
                window_sec=window_sec,
                step_sec=step_sec,
            )
            stream_res["switch_sec"] = None
    else:
        up_probe = st.file_uploader("Upload Probe / Stream ECG CSV", type=["csv"], key="probe_csv")
        if up_probe is None:
            st.info("Upload a probe CSV file to start continuous authentication.")
            return
        probe_sig, _ = read_uploaded_csv(up_probe)
        stream_res = auth.evaluate_stream(
            probe_sig, orig_fs=enroll_fs, window_sec=window_sec, step_sec=step_sec
        )
        stream_res["switch_sec"] = None

    timeline = stream_res["timeline"]
    if not timeline:
        st.error("No valid authentication windows could be evaluated in the probe stream.")
        return

    df_log = pd.DataFrame([d.__dict__ for d in timeline])
    df_log["decision"] = np.where(df_log["state"] == "Authenticated", "ACCEPT", "REJECT / LOCK")

    # Summary KPIs
    latest = timeline[-1]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Latest State", latest.state)
    k2.metric("Latest Trust Score", f"{latest.trust_score:.3f}")
    k3.metric("Predicted Identity", latest.predicted_label or "N/A")
    if stream_res.get("switch_sec") is not None:
        ttl = stream_res.get("time_to_lock_sec")
        ttf = stream_res.get("time_to_flag_sec")
        k4.metric("Intruder Reaction", f"Flag: {ttf}s | Lock: {ttl}s" if ttf is not None else "Not Flagged")
    else:
        auth_rate = 100.0 * float((df_log["state"] == "Authenticated").mean())
        k4.metric("Stream Accept Rate", f"{auth_rate:.1f}%")

    # Plot 1: Raw vs Filtered Signal + R-Peaks
    col_left, col_right = st.columns([2, 1])
    with col_left:
        raw_src = (
            np.concatenate([demo_data["genuine_probe"], demo_data["intruder_probe"]])
            if (stream_mode == "Bundled Demo Recording" and simulate_intruder)
            else (demo_data["genuine_probe"] if stream_mode == "Bundled Demo Recording" else probe_sig)
        )
        raw_resamp = resample_signal(raw_src, enroll_fs, auth.target_fs)
        filt = stream_res["filtered_signal"]
        peaks = stream_res["r_peaks"]
        max_pts = min(len(filt), int(12 * auth.target_fs))
        t_axis = np.arange(max_pts) / auth.target_fs

        fig_sig, ax_sig = plt.subplots(figsize=(8, 3))
        ax_sig.plot(
            t_axis, raw_resamp[:max_pts] - np.mean(raw_resamp[:max_pts]), alpha=0.45, label="Raw (centered)"
        )
        ax_sig.plot(t_axis, filt[:max_pts], linewidth=1.2, label="Filtered (0.5-40 Hz)")
        vis_peaks = peaks[peaks < max_pts]
        ax_sig.scatter(
            vis_peaks / auth.target_fs, filt[vis_peaks], color="red", s=22, zorder=4, label="R-peaks"
        )
        ax_sig.set_title("ECG Signal Preprocessing & R-Peak Detection (First 12s)")
        ax_sig.set_xlabel("Time (s)")
        ax_sig.set_ylabel("Amplitude")
        ax_sig.legend(fontsize=8, loc="upper right")
        ax_sig.grid(alpha=0.3)
        fig_sig.tight_layout()
        st.pyplot(fig_sig)
        plt.close(fig_sig)

    with col_right:
        fig_beat, ax_beat = plt.subplots(figsize=(4.2, 3))
        ax_beat.plot(enroll_info["mean_beat"], linestyle="--", label="Enrolled Mean Beat")
        if stream_res["beats"].shape[0] > 0:
            ax_beat.plot(stream_res["beats"][-1], linewidth=1.5, label="Latest Stream Beat")
        ax_beat.set_title("Current Beat vs Template")
        ax_beat.set_xlabel("Sample (250 Hz)")
        ax_beat.set_ylabel("Z-Score")
        ax_beat.legend(fontsize=8)
        ax_beat.grid(alpha=0.3)
        fig_beat.tight_layout()
        st.pyplot(fig_beat)
        plt.close(fig_beat)

    # Plot 2: Live Trust-Score Timeline
    fig_ts, ax_ts = plt.subplots(figsize=(10, 3.2))
    ax_ts.plot(
        df_log["time_sec"],
        df_log["raw_similarity"],
        alpha=0.45,
        linestyle=":",
        marker=".",
        label="Raw Cosine Similarity",
    )
    ax_ts.plot(
        df_log["time_sec"],
        df_log["trust_score"],
        linewidth=2.2,
        marker="o",
        color="#1f77b4",
        label="EMA Trust Score",
    )
    ax_ts.axhline(threshold, color="green", linestyle="--", label=f"Accept Threshold ({threshold:.2f})")
    ax_ts.axhline(
        threshold - uncertain_margin,
        color="red",
        linestyle="--",
        label=f"Lock Threshold ({threshold - uncertain_margin:.2f})",
    )
    if stream_res.get("switch_sec") is not None:
        ax_ts.axvline(
            stream_res["switch_sec"], color="orange", linewidth=2, linestyle="-.", label="Intruder Takeover"
        )
    ax_ts.set_ylim(-0.3, 1.05)
    ax_ts.set_title("Continuous Authentication Trust-Score Timeline")
    ax_ts.set_xlabel("Stream Time (s)")
    ax_ts.set_ylabel("Similarity / Trust Score")
    ax_ts.legend(fontsize=8, ncol=3, loc="lower left")
    ax_ts.grid(alpha=0.3)
    fig_ts.tight_layout()
    st.pyplot(fig_ts)
    plt.close(fig_ts)

    # Event Log + Downloadable CSV
    st.subheader("3. Authentication Event Log")
    st.dataframe(df_log, width="stretch")
    csv_bytes = df_log.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Event Log (CSV)",
        data=csv_bytes,
        file_name="continuous_auth_log.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
