# Spatio-Temporal Feature Extraction Using CNN-Transformers for Continuous ECG Biometric Recognition

**Project ID:** BT0269 | **Guide:** Mr. Ankit Verma | **Target:** SCOPUS Journal | **SDG Goal:** 3 (Good Health and Well-Being)

> **Academic Research Disclaimer:** This software is an academic B.Tech research prototype for ECG biometric evaluation. It is **not** a medical device, does **not** connect to live clinical hardware in demo mode (it replays recorded PhysioNet or uploaded CSV data), and must **not** be used for clinical diagnosis or real-world security access control.

---

## Architecture Overview

```mermaid
flowchart LR
    A[Raw ECG Stream / WFDB] --> B[Resample 250 Hz + 0.5-40 Hz Bandpass]
    B --> C[Pan-Tompkins R-Peak Detection]
    C --> D[Beat Segmentation & QC Filtering]
    D --> E[N-Beat Sequence: B x N x L]
    E --> F[Per-Beat 1D CNN Stem]
    F --> G[Sinusoidal PosEnc + Transformer Encoder]
    G --> H[Attention Pooling -> L2 Embedding 64d]
    H --> I[Closed-Set ID / Open-Set EER]
    H --> J[EMA Trust Score -> Authenticated / Uncertain / Locked]
```

---

## Repository Structure & File-by-File Explanation (Simple Hinglish)

| File / Folder | Simple Hinglish Explanation |
| :--- | :--- |
| `configs/default.yaml` | Main training settings (sampling rate 250 Hz, `N=5` beats, batch size 32, 25 epochs, AdamW, CPU threads=4). |
| `configs/smoke.yaml` | Fast smoke-test config (sirf 12 subjects, 2 epochs) taaki 1 minute ke andar pura pipeline check ho sake. |
| `data/download.py` | PhysioNet se `ecgiddb` (aur optional `ptbdb` healthy controls) download karta hai, already-downloaded files ko skip karta hai, aur real file statistics print karta hai. |
| `src/preprocess.py` | Signal ko 250 Hz par resample karta hai, 0.5–40 Hz bandpass (+ optional notch) lagata hai, Pan-Tompkins style se R-peaks nikaalta hai, beats segment karke bad beats reject karta hai. |
| `src/dataset.py` | Beats ko `.npz` (`float32`) mein cache karta hai, `N`-beat sequences banata hai, aur **strictly recording/session-wise** train/val/test splits banata hai (zero random beat leakage). Simulated drift perturbations bhi yahin hain. |
| `src/models/heads.py` | Shared 1D CNN beat encoder (`BeatConvEncoder`), sinusoidal positional encoding, attention pooling, aur configurable `Softmax` / `ArcFace` classification head. |
| `src/models/cnn_only.py` | CNN-only baseline: har beat se morphological features nikaalta hai par inter-beat temporal order ignore karta hai. |
| `src/models/transformer_only.py` | Transformer-only baseline: raw beat patches par attention lagata hai bina CNN stem ke. |
| `src/models/cnn_lstm.py` | CNN + LSTM baseline: Transformer attention ki jagah recurrent LSTM se sequence model karta hai. |
| `src/models/cnn_transformer.py` | **Proposed Hybrid CNN-Transformer**: pehle 1D CNN local P-QRS-T details nikaalta hai, fir Transformer self-attention inter-beat dynamics model karta hai. |
| `train.py` | CPU-friendly training script: har epoch par checkpoint save karta hai (`--resume` support), early stopping, aur end mein `results/runs/*.json` save karta hai. |
| `src/evaluate.py` | Rank-1 / Rank-5 accuracy, EER, ROC/DET curves, FAR/FRR operating points, open-set EER, real vs simulated drift, aur laptop CPU latency measure karta hai. |
| `tools/make_tables.py` | Saare `results/runs/*.json` padh kar `results/tables/*.csv` + `.md` tables aur 300 dpi paper-ready PNG figures banata hai. |
| `src/continuous_auth.py` | Part B engine: sliding window embeddings se cosine similarity nikaal kar EMA trust score banata hai aur `Authenticated / Uncertain / Locked` decide karta hai + intruder takeover test. |
| `app.py` | Streamlit dashboard (`--demo` mode ke saath): user enrollment, raw vs filtered ECG + R-peaks, live trust-score timeline, intruder takeover demo, aur CSV audit log download. |
| `docs/EXPLAIN.md` | Viva ke liye simple Hinglish guide (ECG, P-QRS-T, drift, attention, EER, data leakage, continuous auth). |
| `docs/PAPER_DRAFT.md` | IEEE/SCOPUS paper draft (Method, Experimental Setup, Results placeholders, Limitations). |
| `tests/` | `pytest` unit tests: synthetic ECG preprocessing, model shapes, hand-computed EER, no-leakage splits, aur continuous trust-score logic. |

---

## Windows 11 PowerShell Setup

Tested on: **Windows 11, Lenovo IdeaPad 3i, Intel Core i5-1235U, 7.73 GB RAM, CPU-only, Python 3.10.11**.

```powershell
# 1. Create and activate virtual environment
python -m venv .venv --system-site-packages
.venv\Scripts\Activate.ps1

# 2. Install CPU packages (if not already installed)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# 3. Run unit tests
python -m pytest -v

# 4. Download PhysioNet ECG-ID dataset & verify local statistics
python data\download.py --dataset ecgiddb

# 5. Run quick smoke-test training (2 epochs, 12 subjects) + build tables/figures
python train.py --config configs\smoke.yaml --smoke --model cnn_transformer --save-demo-ckpt assets\demo_checkpoint.pt
python tools\make_tables.py

# 6. Launch Streamlit Continuous Authentication Demo locally
python -m streamlit run app.py -- --demo
```

---

## Permanent Cloud Deployment (24/7 Public URL — No Need to Start Locally)

Agar aap chahte hain ki yeh website **hamesha online rahe** aur koi bhi apne laptop ya phone se link khol kar demo dekh sake (bina aapke laptop par start kiye), toh **Streamlit Community Cloud** sabse easy aur free option hai:

1. Project ko GitHub par push karein (datasets `.gitignore` mein excluded hain; sirf code, `assets/demo_checkpoint.pt` [~495 KB], aur `data/sample_demo/demo_ecg.npz` [~37 KB] push honge):
   ```powershell
   git init
   git add .
   git commit -m "Add BT0269 CNN-Transformer ECG Biometric project and Streamlit demo"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. [https://share.streamlit.io](https://share.streamlit.io) par apne GitHub account se login karein.
3. **Create app** -> apna repository select karein, Branch: `main`, **Main file path:** `app.py`, Python version: `3.10`.
4. **Deploy** click karein (~2–3 minutes mein ek permanent `https://<your-app>.streamlit.app` link ban jayega).
   - `app.py` automatically bundled demo recording (`data/sample_demo/demo_ecg.npz`) aur pretrained checkpoint (`assets/demo_checkpoint.pt`) load kar leta hai — kisi extra flag ki zaroorat nahi!
   - Alternative Docker option ke liye `Dockerfile` bhi repo mein included hai (e.g., Hugging Face Spaces / Render).

---

## Dataset Statistics & Split Protocol

### Verified Local PhysioNet ECG-ID (`ecgiddb`) Statistics
Measured directly from downloaded `.hea`/`.dat` files by `python data\download.py --dataset ecgiddb`:
- **Subjects:** 90 (`Person_01` to `Person_90`)
- **Total Recordings:** 310 (`min=1`, `median=2.0`, `max=22` per subject)
- **Subjects with >= 2 Recordings:** 89
- **Subjects with >= 2 Calendar Dates (`.hea` header):** 20
- **Sampling Rate & Channels:** 500.0 Hz, 2 channels (Lead I used)
- **Recording Duration:** 20.0 s each (103.33 minutes total)

> **Note on CYBHi & PTB:** CYBHi (~464 MB) is hosted on Zenodo rather than PhysioNet WFDB servers and is not fetched by `wfdb`. Therefore, real temporal shift is evaluated via ECG-ID multi-recording/date-gap splits (plus optional PTB healthy controls via `--dataset ptbdb`), supplemented by controlled perturbations explicitly labeled **Simulated Drift** (`awgn_snr_*`, `baseline_wander`, `hr_scale_*`).

### Zero-Leakage Split Protocol
Beats are **never** randomly split across train/val/test:
- Subjects with $\ge 3$ recordings: `rec[:-2]` $\rightarrow$ Train, `rec[-2]` $\rightarrow$ Val, `rec[-1]` $\rightarrow$ strictly unseen Test.
- Subjects with $2$ recordings: `rec[0]` is split temporally (`[train | 2-beat purge gap | val]`), keeping `rec[1]` 100% unseen for Test.
- Open-set verification partitions subjects disjointly (70% known / 15% val-unknown / 15% test-unknown).

---

## Measured Full-Cohort Multi-Seed Results (CPU, 3 Seeds: 42, 43, 44, Strictly Leak-Free)

> **Zero-Leakage Protocol Note:**
> - **Cross-Session (`cross_session`):** Model trains and validates strictly on Session 1 (`rec_0` split `[train | purge=2 | val]`). All later recordings (`rec_1+`) are 100% unseen until test/verification (`4,543` sequences on ECG-ID, `3,308` on PTB).
> - **Subject-Disjoint Open-Set (`open_set`):** `62` known subjects trained on `rec_0`, `13` validation-unknown subjects for threshold calibration, and `13` completely unseen test-unknown subjects.
> - **Dataset Eligibility:** On ECG-ID (`90` subjects), `Person_74` has 1 recording and `Person_13` failed `r >= 0.70` QC on `rec_1`, leaving **88 multi-recording subjects**. On PTB Healthy Controls, all **14 multi-visit subjects** (`42` recordings, `1000 Hz`, `82.63 min`) are used.

### 1. Multi-Seed Summary (`results/tables/multiseed_summary.md`)

| Dataset | Protocol | Model | Params | Rank-1 (%) Mean ± SD | Verif EER (%) Mean ± SD | Multi-Day R1 (%) | Open-Set EER (%) | $p$ vs `cnn_param_matched` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ecgiddb` | `cross_session` | `transformer_only` | 46,617 | 57.41 ± 7.72 | 11.60 ± 3.14 | 40.19 ± 10.97 | N/A | 0.0276 |
| `ecgiddb` | `cross_session` | `cnn_lstm` | 136,568 | 73.42 ± 1.45 | 6.22 ± 0.56 | 50.02 ± 0.72 | N/A | 0.0027 |
| `ecgiddb` | `cross_session` | `cnn_only` | 103,160 | 76.93 ± 4.35 | 5.60 ± 0.41 | 60.46 ± 7.65 | N/A | 0.2113 |
| `ecgiddb` | `cross_session` | **`cnn_param_matched`** | 138,216 | **81.03 ± 1.04** | **4.73 ± 0.13** | **67.74 ± 4.12** | N/A | — |
| `ecgiddb` | `cross_session` | `cnn_transformer` | 138,873 | 76.20 ± 1.55 | 5.72 ± 0.33 | 59.47 ± 5.64 | N/A | 0.0789 |
| `ecgiddb` | `open_set` | `cnn_only` | 101,470 | 73.95 ± 5.79 | 5.79 ± 1.07 | 57.99 ± 14.39 | **25.97 ± 4.46** | 0.5267 |
| `ecgiddb` | `open_set` | `cnn_param_matched` | 136,526 | **76.60 ± 9.51** | **5.64 ± 1.86** | **64.09 ± 19.30** | 27.22 ± 7.66 | — |
| `ecgiddb` | `open_set` | `cnn_transformer` | 137,183 | **76.60 ± 2.90** | 6.33 ± 2.79 | 60.02 ± 7.57 | 28.57 ± 11.20 | 0.9994 |
| `ptbdb` | `cross_session` | `cnn_only` | 98,350 | 91.03 ± 2.20 | 3.00 ± 0.75 | 84.39 ± 3.83 | N/A | 0.5003 |
| `ptbdb` | `cross_session` | `cnn_param_matched` | 133,406 | **92.16 ± 4.23** | 2.96 ± 0.94 | **86.64 ± 6.89** | N/A | — |
| `ptbdb` | `cross_session` | `cnn_transformer` | 134,063 | 90.93 ± 2.22 | **2.50 ± 0.14** | 84.29 ± 3.91 | N/A | 0.6057 |

### 2. Quantified Continuous Authentication (`results/tables/continuous_auth_benchmark.md`, $N = 88$ Subjects)

| EMA $\alpha$ | Threshold | Genuine Auth (%) | Genuine False Lock (%) | Intruder Lock Rate (%) | Time-to-Flag (s) | Time-to-Lock (s) | Post-Takeover Accept (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.20 | 0.321 | 95.23 ± 20.96 | 4.55 ± 20.95 | 84.09 | 6.34 ± 3.02 (p95=10.50) | 7.61 ± 3.67 (p95=12.35) | 35.80 |
| **0.35** | 0.321 | 95.00 ± 21.06 | 4.77 ± 21.01 | 86.36 | 4.41 ± 2.25 (p95=7.00) | 5.32 ± 2.98 (p95=10.50) | 27.10 |
| 0.50 | 0.321 | 94.77 ± 21.09 | 4.85 ± 21.08 | **87.50** | 3.74 ± 2.23 (p95=6.00) | 4.31 ± 2.55 (p95=7.00) | 23.41 |

### Reproduce All Multi-Seed Benchmarks & Tables on CPU
```powershell
python data\download.py --dataset all
python tools\run_experiments.py --seeds 42 43 44 --epochs 20
```
If your laptop sleeps or shuts down mid-run, re-run `tools\run_experiments.py` (it automatically skips completed JSONs) or append `--resume` to `train.py`.

---

## Limitations

1. **Modest Dataset Cohort:** ECG-ID has 90 subjects (88 multi-recording eligible) with 20-second resting recordings (20 subjects span $\ge 2$ calendar dates); PTB adds 14 healthy controls (7 spanning $\ge 2$ dates). Results reflect short-to-medium session shift rather than multi-year physiological aging.
2. **Simulated vs. Real Drift:** Additive Gaussian noise, baseline wander, and heart-rate scaling are controlled synthetic approximations and are explicitly labeled `Sim:` in tables.
3. **CPU-Only Training Budget:** Models are kept compact (~47K–139K parameters) to fit 7.73 GB RAM and CPU execution without GPU acceleration.
4. **Demo Scope:** The Streamlit dashboard replays recorded PhysioNet or uploaded CSV data; it is not connected to live ECG hardware and makes no clinical or security-grade guarantees.
