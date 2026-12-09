# Spatio-Temporal Feature Extraction Using CNN-Transformers for Continuous ECG Biometric Recognition

**Project ID:** BT0269 | **Target Venue:** SCOPUS-Indexed Journal | **SDG Alignment:** Goal 3 (Good Health and Well-Being)  
**Guide:** Mr. Ankit Verma | **Department of Computer Science & Engineering**

---

## Abstract

Electrocardiogram (ECG)-based biometric recognition offers intrinsic resistance to presentation spoofing, yet real-world deployment faces cross-session variability ("temporal drift"), unknown impostors (open-set rejection), and continuous stream monitoring requirements. We present a strictly controlled, leak-free evaluation of a lightweight hybrid **CNN-Transformer** architecture against **CNN-Only**, **Parameter-Matched CNN**, **Transformer-Only**, and **CNN-LSTM** baselines across two PhysioNet databases (**ECG-ID**, 90 subjects, 88 multi-recording eligible; **PTB Diagnostic ECG Healthy Controls**, 14 multi-visit subjects, 42 recordings) and three strictly isolated protocols (**Cross-Session**, **Subject-Disjoint Open-Set**, and **Continuous Sliding-Window Authentication**), evaluated over 3 random seeds (`42, 43, 44`) with 95% confidence intervals and paired $t$-tests.

On ECG-ID cross-session evaluation (Session 1 enrolment only; 4,543 strictly unseen later-session sequences), the hybrid CNN-Transformer (`138.9K` params) achieves **76.20 ± 1.55% Rank-1** and **5.72 ± 0.33% EER**, substantially outperforming Transformer-Only (`57.41 ± 7.72%`, `p = 0.0276` vs. param-matched) and CNN-LSTM (`73.42 ± 1.45%`), while revealing that an equal-capacity 4-block **Parameter-Matched CNN** (`138.2K` params) achieves **81.03 ± 1.04% Rank-1** and **4.73 ± 0.13% EER** (`p = 0.0789`) in the low-shot single-session (20 s) regime. On longer-duration PTB cross-session recordings (`3,308` unseen test sequences), CNN-Transformer attains the **lowest verification EER (`2.50 ± 0.14%`)**. Under strictly subject-disjoint open-set evaluation (`62` known / `13` calibration-unknown / `13` test-unknown), all models experience realistic unknown-impostor degradation (`25.97%–28.57%` open-set EER), highlighting open-set thresholding as a primary deployment bottleneck. Finally, across `88` continuous authentication takeover trials, EMA trust-score smoothing ($\alpha = 0.35$) maintains **95.00% genuine authenticated time** (`4.77%` false lock) while locking out unseen intruders in **5.32 ± 2.98 s** (`86.36%` lock rate).

---

## I. Methodology

### A. Preprocessing & Quality Control (`src/preprocess.py`)
Single-lead (Lead I) ECG signals are resampled via polyphase filtering to $f_s = 250\text{ Hz}$ and filtered using a zero-phase 4th-order Butterworth bandpass filter ($0.5\text{--}40.0\text{ Hz}$). R-peaks are detected via a Pan-Tompkins-style pipeline (5–15 Hz bandpass, derivative, squaring, 150 ms moving-window integration, adaptive thresholding with 300 ms refractory period, and local apex refinement). Beats are segmented over $[-280\text{ ms}, +440\text{ ms}]$ ($L = 180$ samples), filtered by RR-interval bounds ($300\text{--}2000\text{ ms}$), amplitude sanity checks, and Pearson correlation ($r \ge 0.70$) against the per-recording median beat, and individually z-score normalized.

### B. Zero-Leakage Protocols (`src/dataset.py`)
1. **Cross-Session Protocol (`cross_session`):** Training and early-stopping validation come *exclusively* from Session 1 (`rec_0`, split chronologically with a 2-beat purge gap `[train | purge | val]`). Enrolment templates are built from `rec_0`, and **all later recordings (`rec_1+`) are 100% unseen** until final testing, verification EER, and session/date-gap drift evaluation.
2. **Subject-Disjoint Open-Set Protocol (`open_set`):** Subjects are partitioned disjointly per seed into **70% known (`62`) / 15% val-unknown (`13`) / 15% test-unknown (`13`)**. Models train exclusively on known subjects' `rec_0`; `val-unknown` calibrates the cosine rejection threshold; `test-unknown` subjects are never seen during training or threshold tuning.
3. **Cohort Eligibility:** Out of 90 ECG-ID subjects, `Person_74` has only 1 recording and `Person_13` failed `r >= 0.70` correlation QC on `rec_1` (`0/30` beats kept), leaving **88 subjects** (`309` valid recordings, `7,556` beats). On PTB Healthy Controls, all **14 multi-visit subjects** (`42` recordings, `5,183` beats) are retained.

### C. Architectures & Parameter-Matched Baseline (`src/models/`)
- **CNN-Only (`103.2K` params):** 4-block 1D CNN (`cnn_channels=32`) + mean pooling over $N=5$ beats.
- **Parameter-Matched CNN (`138.2K` params):** 4-block 1D CNN (`cnn_channels=40`, `max_channels=144`, `d_model=88`) matching the hybrid model within **0.47% parameters**.
- **Transformer-Only (`46.6K` params):** Patch projection (`patch_size=15`) + 1-layer Transformer + attention pooling.
- **CNN-LSTM (`136.6K` params):** Identical 4-block CNN stem + 1-layer LSTM across $N=5$ beats.
- **CNN-Transformer (`138.9K` params):** Identical 4-block CNN stem + scaled sinusoidal positional encoding (`0.1 * pe`) + 1-layer multi-head self-attention (`nhead=4`) with residual fusion (`h_cnn + Transformer(h)`) and hybrid mean+attention pooling into an L2-normalized 64-d embedding.

### D. Continuous Authentication Engine (`src/continuous_auth.py`)
A sliding window ($W = 6.0\text{ s}$, step $1.0\text{ s}$) extracts recent beats, computes cosine similarity against the Session-1 template, and updates an Exponential Moving Average (EMA) trust score $S_t = \alpha \cdot \text{sim}_t + (1 - \alpha) \cdot S_{t-1}$ across states **Authenticated** ($S_t \ge \tau$), **Uncertain** ($\tau - 0.08 \le S_t < \tau$), and **Locked** ($S_t < \tau - 0.08$), with $\tau = 0.321$ from the validation/EER operating point.

---

## II. Results (3 Seeds: 42, 43, 44; Strictly Leak-Free)

### Table I: Multi-Seed Cross-Session Identification & Verification
*(Source: `results/tables/multiseed_summary.md`)*

| Dataset | Model | Params | Rank-1 (%) Mean ± SD | Verif EER (%) Mean ± SD | Multi-Day R1 (%) Mean ± SD | $p$ vs. Param-Matched |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ECG-ID** (88 subs, 4,543 test) | Transformer-Only | 46,617 | 57.41 ± 7.72 | 11.60 ± 3.14 | 40.19 ± 10.97 | 0.0276 |
| **ECG-ID** (88 subs, 4,543 test) | CNN-LSTM | 136,568 | 73.42 ± 1.45 | 6.22 ± 0.56 | 50.02 ± 0.72 | 0.0027 |
| **ECG-ID** (88 subs, 4,543 test) | CNN-Only | 103,160 | 76.93 ± 4.35 | 5.60 ± 0.41 | 60.46 ± 7.65 | 0.2113 |
| **ECG-ID** (88 subs, 4,543 test) | **CNN-Param-Matched** | 138,216 | **81.03 ± 1.04** | **4.73 ± 0.13** | **67.74 ± 4.12** | — |
| **ECG-ID** (88 subs, 4,543 test) | **CNN-Transformer** | 138,873 | 76.20 ± 1.55 | 5.72 ± 0.33 | 59.47 ± 5.64 | 0.0789 |
| **PTB** (14 subs, 3,308 test) | CNN-Only | 98,350 | 91.03 ± 2.20 | 3.00 ± 0.75 | 84.39 ± 3.83 | 0.5003 |
| **PTB** (14 subs, 3,308 test) | CNN-Param-Matched | 133,406 | **92.16 ± 4.23** | 2.96 ± 0.94 | **86.64 ± 6.89** | — |
| **PTB** (14 subs, 3,308 test) | **CNN-Transformer** | 134,063 | 90.93 ± 2.22 | **2.50 ± 0.14** | 84.29 ± 3.91 | 0.6057 |

### Table II: Subject-Disjoint Open-Set Recognition (ECG-ID, 62 Known / 13 Val-Unk / 13 Test-Unk, 3 Seeds)
*(Source: `results/tables/multiseed_summary.md` & `results/tables/open_set_results.md`)*

| Model | Params | Known Rank-1 (%) | Closed Verif EER (%) | True Open-Set EER (%) | $p$ vs. Param-Matched |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CNN-Only | 101,470 | 73.95 ± 5.79 | 5.79 ± 1.07 | **25.97 ± 4.46** | 0.5267 |
| CNN-Param-Matched | 136,526 | **76.60 ± 9.51** | **5.64 ± 1.86** | 27.22 ± 7.66 | — |
| **CNN-Transformer** | 137,183 | **76.60 ± 2.90** | 6.33 ± 2.79 | 28.57 ± 11.20 | 0.9994 |

### Table III: Quantified Continuous Authentication & Intruder Takeover ($N = 88$ Unseen Session-2 Streams)
*(Source: `results/tables/continuous_auth_benchmark.md`)*

| EMA $\alpha$ | Threshold | Genuine Auth (%) | Genuine False Lock (%) | Intruder Lock Rate (%) | Time-to-Flag (s) | Time-to-Lock (s) | Post-Takeover Accept (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.20 | 0.321 | **95.23 ± 20.96** | **4.55 ± 20.95** | 84.09 | 6.34 ± 3.02 (p95=10.50) | 7.61 ± 3.67 (p95=12.35) | 35.80 |
| **0.35** | 0.321 | 95.00 ± 21.06 | 4.77 ± 21.01 | 86.36 | 4.41 ± 2.25 (p95=7.00) | 5.32 ± 2.98 (p95=10.50) | 27.10 |
| 0.50 | 0.321 | 94.77 ± 21.09 | 4.85 ± 21.08 | **87.50** | **3.74 ± 2.23** (p95=6.00) | **4.31 ± 2.55** (p95=7.00) | **23.41** |

---

## III. Key Findings & Limitations

1. **Importance of Parameter-Matched Baselines:** Under strict single-session 20 s enrolment (`~13` training sequences per subject), widening the 1D CNN (`CNN-Param-Matched`, 138.2K params) outperforms adding a Transformer block (`81.03%` vs. `76.20%`, $p = 0.0789$). However, CNN-Transformer consistently outperforms `Transformer-Only` (`+18.79%`) and `CNN-LSTM` (`+2.78%`), reduces open-set Rank-1 variance (`±2.90%` vs. `±9.51%`), and achieves the lowest verification EER on PTB (`2.50 ± 0.14%`).
2. **True Open-Set Gap:** Removing train/test subject leakage exposes a sharp gap between closed-set verification (`~5–6%` EER) and unseen-impostor open-set rejection (`~26–29%` EER), showing that cosine softmax embeddings trained on single 20 s sessions need stronger metric-learning or multi-session enrolment for open-set deployment.
3. **Cohort & Demo Scope:** ECG-ID includes 20 subjects spanning distinct calendar dates (`median=2` recordings) and PTB includes 14 healthy controls (`7` with distinct dates); longer multi-month ambulatory cohorts (e.g., off-the-person CYBHi) remain important future work. The Streamlit dashboard replays recorded PhysioNet/CSV signals for academic demonstration only.
