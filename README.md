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

## Measured Phase A Multi-Seed Results (CPU, 5 Seeds Cross-Session & 5×3 Open-Set, Strictly Leak-Free)

> **Zero-Leakage & Pre-Registration Status Note:**
> - **Pre-Registration Status (`docs/PREREGISTRATION.md`):** On default Phase A runs (`N=5`, single-session enrolment, `20` epochs, no augmentation), the pre-registered criterion (**Hybrid CNN-Transformer beating Parameter-Matched CNN on both ECG-ID Rank-1 and EER**) is **NOT met** (`75.34%` vs `80.43%`, `p_holm=0.0332`; `5.80%` vs `4.83%` EER, `p_holm=0.0105`). Measured CPU inference latency of `cnn_transformer` across 5 seeds is **`2.62 ± 0.09 ms/seq`** (`~0.52 ms/beat`).
> - **Cross-Session (`cross_session`):** Model trains and validates strictly on Session 1 (`rec_0` split `[train | purge=2 | val]`). All later recordings (`rec_1+`) are 100% unseen until test/verification (`4,543` sequences on ECG-ID, `3,308` on PTB).
> - **Subject-Disjoint Open-Set (`open_set`):** 5 fixed partitions (`experiments/splits/open_set_k{0..4}.json`, ~53 known / ~18 val-unknown / ~17 test-unknown subjects) × 3 seeds = 15 runs per model.
> - **Dataset Eligibility:** On ECG-ID (`90` subjects), `Person_74` has 1 recording and `Person_13` failed `r >= 0.70` QC on `rec_1`, leaving **88 multi-recording subjects**. On PTB Healthy Controls, all **14 multi-visit subjects** (`42` recordings, `1000 Hz`, `82.63 min`) are used.

### 1. Multi-Seed Summary (`results/tables/multiseed_summary.md`)

| Dataset | Protocol | Model | Seeds | Params | Rank-1 (%) Mean ± SD | Verif EER (%) Mean ± SD | Multi-Day R1 (%) | Open-Set EER (%) | Scope / $p$ vs `cnn_param_matched` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ecgiddb` | `cross_session` | `transformer_only` | 5 | 46,617 | 56.29 ± 5.69 | 11.28 ± 2.34 | 37.17 ± 8.91 | N/A | Exploratory ($p=0.0005 / 0.0062$) |
| `ecgiddb` | `cross_session` | `cnn_lstm` | 5 | 136,568 | 73.20 ± 1.09 | 6.72 ± 0.93 | 49.96 ± 0.95 | N/A | Exploratory ($p=0.0007 / 0.0034$) |
| `ecgiddb` | `cross_session` | `cnn_only` | 5 | 103,160 | 77.58 ± 3.62 | 5.41 ± 0.49 | 61.06 ± 7.03 | N/A | Exploratory ($p=0.1215 / 0.1403$) |
| `ecgiddb` | `cross_session` | **`cnn_param_matched`** | 5 | 138,216 | **80.43 ± 2.10** | **4.83 ± 0.76** | **66.21 ± 5.94** | N/A | Reference |
| `ecgiddb` | `cross_session` | `cnn_transformer` | 5 | 138,873 | 75.34 ± 2.06 | 5.80 ± 0.48 | 57.70 ± 4.68 | N/A | Primary ($p_{\text{holm}}=0.0332 / 0.0105$) |
| `ecgiddb` | `open_set` | `cnn_only` | 15 (5×3) | 100,820 | 78.94 ± 5.01 | 6.03 ± 1.20 | 65.60 ± 11.62 | 27.05 ± 4.22 | Exploratory |
| `ecgiddb` | `open_set` | `cnn_param_matched` | 15 (5×3) | 135,876 | **80.41 ± 4.22** | **5.28 ± 0.74** | **67.39 ± 11.39** | **25.76 ± 4.35** | Reference |
| `ecgiddb` | `open_set` | `cnn_transformer` | 15 (5×3) | 136,533 | 77.10 ± 6.33 | 6.39 ± 1.74 | 63.88 ± 14.18 | 26.61 ± 5.71 | Exploratory |
| `ptbdb` | `cross_session` | `cnn_only` | 5 | 98,350 | 90.02 ± 3.14 | 3.13 ± 0.58 | 82.70 ± 5.37 | N/A | Exploratory ($p=0.2614 / 0.3920$) |
| `ptbdb` | `cross_session` | `cnn_param_matched` | 5 | 133,406 | **91.92 ± 3.02** | 3.77 ± 1.51 | **86.14 ± 4.92** | N/A | Reference |
| `ptbdb` | `cross_session` | `cnn_transformer` | 5 | 134,063 | 89.93 ± 2.22 | **2.60 ± 0.26** | 82.58 ± 3.84 | N/A | Exploratory ($p=0.1815 / 0.1646$) |

### 2. Quantified Continuous Authentication (`results/tables/continuous_auth_benchmark.md`, $n = 41$ Multi-Visit Subjects, 3 Seeds, `rec_1` Threshold Calibration $\to$ `rec_2+` Evaluation)

| EMA $\alpha$ | `rec_1` Threshold | Subjects | Genuine Auth (%) | False Lock (%) | Intruder Lock Rate (%) | Time-to-Flag (s) | Time-to-Lock (s) | Post-Takeover Accept (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.20 | 0.339 | `n=41` | **96.23 ± 0.71** | **3.26 ± 0.70** | 84.55 ± 1.41 | 6.62 ± 0.38 | 7.63 ± 0.26 | 35.97 ± 1.88 |
| **0.35** | 0.339 | `n=41` | 95.93 ± 0.77 | 3.54 ± 0.87 | 84.55 ± 1.41 | 4.77 ± 0.26 | 5.16 ± 0.17 | 27.02 ± 2.30 |
| 0.50 | 0.339 | `n=41` | 95.49 ± 0.47 | 3.71 ± 0.85 | **86.99 ± 3.73** | **4.04 ± 0.21** | **4.36 ± 0.19** | **23.72 ± 1.86** |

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
