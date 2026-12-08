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

## Measured Full-Cohort Results (CPU, 88 Cross-Session Subjects, 25 Epochs)

> **Dataset Eligibility Note:** Out of 90 subjects in PhysioNet ECG-ID, `Person_74` has only 1 recording in the official dataset and `Person_13` failed correlation QC (`r >= 0.70`) on `rec_1`, leaving **88 subjects** (`309` valid recordings, `7,556` beats, `1,817` unseen test sequences) for strict zero-leakage cross-recording evaluation.

| Model | Params | Size (MB) | Measured Epoch (s) | CPU Latency (ms/seq) | Rank-1 (%) | Rank-5 (%) | Verif EER (%) | AUROC | Open-Set EER (%) | Multi-Day Drift R1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn_only` | 53,752 | 0.65 | 15.63 | 3.20 | 84.59 | 95.43 | 4.51 | 0.9870 | 4.12 | 80.61 |
| `transformer_only` | 80,089 | 0.96 | 11.70 | 3.06 | 83.98 | 92.90 | 4.36 | 0.9839 | 3.12 | 89.02 |
| `cnn_lstm` | 120,440 | 1.42 | 16.96 | 4.42 | 81.78 | 94.33 | 4.34 | 0.9850 | 3.92 | 86.58 |
| `cnn_transformer` (`pos=False`) | 122,937 | 1.47 | 18.08 | 6.86 | 84.81 | 95.05 | 4.12 | 0.9837 | 3.56 | 84.73 |
| `cnn_transformer` (`arcface`) | 122,849 | 1.47 | 18.96 | 5.81 | 81.84 | 94.99 | 4.63 | 0.9835 | 4.27 | 86.87 |
| **`cnn_transformer` (Proposed)** | **122,937** | **1.47** | **17.21** | **5.28** | **86.46** | **94.44** | **4.54** | **0.9843** | **4.26** | **87.23** |

### Reproduce Full Runs on CPU
```powershell
python train.py --config configs\default.yaml --model cnn_only
python train.py --config configs\default.yaml --model transformer_only
python train.py --config configs\default.yaml --model cnn_lstm
python train.py --config configs\default.yaml --model cnn_transformer
python train.py --config configs\default.yaml --model cnn_transformer --pos-enc false
python train.py --config configs\default.yaml --model cnn_transformer --head arcface
python tools\make_tables.py
```
If your laptop sleeps or shuts down mid-run, append `--resume` to continue from the last saved epoch checkpoint.

---

## Limitations

1. **Modest Dataset Cohort:** ECG-ID has 90 subjects with 20-second resting recordings; only 20 subjects have recordings spanning $\ge 2$ calendar dates (`median=2` recordings/subject). Cross-recording results represent short-to-medium session shift rather than multi-year physiological drift.
2. **Simulated vs. Real Drift:** Additive Gaussian noise, baseline wander, and heart-rate scaling are controlled synthetic approximations and are explicitly labeled `Sim:` in tables.
3. **CPU-Only Training Budget:** Models are kept compact (~49K–118K parameters) to fit 7.73 GB RAM and CPU execution without GPU acceleration.
4. **Demo Scope:** The Streamlit dashboard replays recorded PhysioNet or uploaded CSV data; it is not connected to live ECG hardware and makes no clinical or security-grade guarantees.
