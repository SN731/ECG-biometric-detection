# Spatio-Temporal Feature Extraction Using CNN–Transformers for Continuous ECG Biometric Recognition

**Sneha Tiwari** (23SCSE1011452), **Subham Nagar** (23SCSE1011026), and **Mr. Ankit Verma** (Guide)  
*School of Computer Science and Engineering, Galgotias University, Greater Noida, India*  
*Project ID: BT0269 | Target Venue: IEEE / SCOPUS Journal | SDG Alignment: Goal 3 (Good Health and Well-Being)*

---

## Abstract

Electrocardiogram (ECG)-based biometric recognition offers strong resistance against presentation spoofing because cardiac electrical dynamics are intrinsic and difficult to replicate. However, practical deployment is challenged by inter-session morphological variability ("temporal drift"), unknown impostors in open-set scenarios, and the need for continuous stream verification rather than one-shot authentication. In this paper, we conduct a strictly leak-free, pre-registered empirical benchmark comparing a lightweight **Hybrid CNN–Transformer** against **CNN-Only**, **Parameter-Matched CNN**, **CNN-LSTM**, and **Transformer-Only** baselines across two PhysioNet databases (**ECG-ID**, 90 volunteers, 88 multi-recording eligible; **PTB Diagnostic ECG Healthy Controls**, 14 multi-visit volunteers, 42 recordings) and three strictly isolated protocols (**Cross-Session**, **Subject-Disjoint Open-Set**, and **Continuous Sliding-Window Authentication**). Evaluated across five random seeds (`42–46`) with single-session enrolment (`rec_0` only) and completely unseen probe recordings (`rec_1+`), the Hybrid CNN–Transformer (`138.9K` parameters, `2.62 ± 0.09 ms` CPU latency per 5-beat sequence across 5 seeds) achieves **75.34 ± 2.06% Rank-1** and **5.80 ± 0.48% EER** on ECG-ID, substantially outperforming Transformer-Only (`56.29 ± 5.69%` Rank-1) and CNN-LSTM (`73.20 ± 1.09%` Rank-1). Crucially, fair parameter matching reveals that a deeper/wider **Parameter-Matched CNN** (`138.2K` parameters) achieves **80.43 ± 2.10% Rank-1** (`p_holm = 0.0332`) and **4.83 ± 0.76% EER** (`p_holm = 0.0105`) on short 20 s resting ECG-ID sessions, whereas the Hybrid CNN–Transformer achieves the lowest cross-session verification EER on longer-duration **PTB** recordings (**2.60 ± 0.26% EER** vs. `3.77 ± 1.51%` for Parameter-Matched CNN). Subject-disjoint open-set testing (`k0–k4`, 5 folds × 3 seeds = 15 runs/model) exposes realistic unknown-impostor EER (`25.76%–27.05%`) masked by earlier leaky splits. Finally, across `n = 41` multi-visit subjects (`rec_0` enroll, `rec_1` calibration, unseen `rec_2+` stream evaluation over 3 seeds), Exponential Moving Average (EMA) continuous trust scoring ($\alpha = 0.35$) sustains **95.93 ± 0.77% genuine authenticated time** (`3.54 ± 0.87%` false lock) while locking out simulated intruder takeovers in **5.16 ± 0.17 s** (`84.55 ± 1.41%` lock rate).

**Index Terms—** ECG biometrics, CNN–Transformer, continuous authentication, temporal drift, open-set recognition, equal error rate, leak-free evaluation.

---

## I. Introduction

Conventional physical and behavioral biometric modalities—such as fingerprints, facial recognition, and voice—suffer from known spoofing vulnerabilities (e.g., silicone molds, high-resolution photographs, and deepfake audio) and typically operate only as one-shot entry checks at login time [1], [2]. Electrocardiogram (ECG) signals provide an intrinsic physiological biometric driven by individual cardiac geometry, myocardial mass, Purkinje fiber conduction pathways, and autonomic regulation, offering inherent liveness detection [3].

Despite strong anti-spoofing properties, real-world ECG authentication faces three major engineering and scientific challenges:
1. **Temporal Drift & Cross-Session Shift:** Heart rate, P-QRS-T amplitudes, and T-wave morphology fluctuate naturally over hours and days due to stress, posture, fatigue, physical activity, and electrode placement [4].
2. **Architectural Trade-offs & Unfair Comparisons:** 1D Convolutional Neural Networks (CNNs) excel at extracting local morphological patterns within single heartbeats but disregard inter-beat dynamics, whereas pure Transformers lack local inductive bias for sharp QRS complexes [5]. Moreover, many hybrid architectures in prior literature compare a larger hybrid model against a smaller CNN baseline without matching parameter counts or enforcing strict session isolation [6].
3. **One-Shot vs. Continuous Verification:** Practical session security requires continuously monitoring an incoming ECG stream, smoothing noisy heartbeat scores, and rapidly locking the session if an unauthorized user takes over.

To address these gaps rigorously, this work makes the following contributions:
- **Leak-Free Multi-Protocol Benchmark:** We enforce strict chronological and subject-disjoint splits across **Cross-Session Identification/Verification** (`rec_0` training/validation only; unseen `rec_1+` test), **Fixed-Partition Open-Set Recognition** (`experiments/splits/open_set_k{0..4}.json`), and **Continuous Authentication** (`rec_0` enroll, `rec_1` threshold calibration, strictly unseen `rec_2+` evaluation).
- **Parameter-Matched Hybrid CNN–Transformer:** We design a lightweight CPU-deployable CNN–Transformer (`138.9K` params) combining a 4-block 1D CNN stem, scaled sinusoidal positional encoding, residual self-attention across consecutive beats ($N = 5$), and hybrid mean+attention pooling, benchmarked against a **Parameter-Matched CNN** (`138.2K` params, `< 0.5%` gap).
- **Pre-Registered Multi-Seed Statistical Rigor:** Following a committed pre-registration (`docs/PREREGISTRATION.md`), we evaluate across 5 seeds (`42–46`) on two PhysioNet datasets (`ECG-ID` and `PTB`), reporting subject-level cluster bootstrap 95% confidence intervals and Holm–Bonferroni corrected $p$-values.
- **End-to-End Continuous Authentication System:** We implement and quantify an EMA trust-score engine across `n = 41` multi-visit subjects and deploy an interactive Streamlit prototype (`https://ecg-biometric-bt0269.streamlit.app/`).

---

## II. Methodology

### A. Signal Preprocessing and Quality Control (`src/preprocess.py`)
Let $x[n]$ denote a raw Lead-I ECG recording at sampling rate $f_{\text{orig}}$ (`500 Hz` in ECG-ID, `1000 Hz` in PTB). Each recording undergoes four deterministic steps:
1. **Polyphase Resampling:** Resampled to a uniform $f_s = 250\text{ Hz}$ using rational polyphase filtering (`scipy.signal.resample_poly`) in `float32` precision.
2. **Zero-Phase Bandpass Filtering:** Filtered with a 4th-order Butterworth bandpass filter ($0.5\text{--}40.0\text{ Hz}$, `sosfiltfilt`) to attenuate baseline wander and high-frequency electromyographic artifacts (with an optional 50/60 Hz IIR notch filter).
3. **Pan–Tompkins-Style R-Peak Localization:** A $5\text{--}15\text{ Hz}$ QRS bandpass filter, first-order differentiation, sample-wise squaring, $150\text{ ms}$ moving-window integration, and adaptive peak thresholding with a $300\text{ ms}$ refractory constraint identify candidate R-peaks, followed by $\pm 60\text{ ms}$ local apex refinement.
4. **Beat Segmentation and Quality Control (QC):** Each heartbeat is extracted over $[-280\text{ ms}, +440\text{ ms}]$ around its R-peak ($L = 180$ samples @ $250\text{ Hz}$). Beats are rejected if they touch signal boundaries, violate physiological RR bounds ($300\text{--}2000\text{ ms}$), exhibit flatline/spike artifacts ($\sigma < 10^{-6}$ or $\max|z| > 12$), or have Pearson correlation $r < 0.70$ against the recording's median beat template. Retained beats are individually z-score normalized.

### B. Spatio-Temporal Sequence Construction and Split Hygiene (`src/dataset.py`)
Consecutive valid beats within a recording are grouped into overlapping spatio-temporal windows $\mathbf{X} \in \mathbb{R}^{N \times L}$ ($N = 5$ beats, stride $1$) without ever crossing recording boundaries.

To eliminate beat-level and recording-level data leakage:
- **Cross-Session Protocol (`cross_session`):** Training and early-stopping validation use *only* Session 1 (`rec_0`), partitioned chronologically with a 2-beat purge gap `[train (75%) | purge | val]`. Enrolment templates are computed from `rec_0`, and all subsequent recordings (`rec_1+`) are strictly held out for test identification, verification EER, and session/date-gap drift analysis.
- **Subject-Disjoint Open-Set Protocol (`open_set`):** Eligible subjects are split into 5 fixed folds (`experiments/splits/open_set_k{0..4}.json`), each assigning ~60% (`52–54`) as **Known**, ~20% (`17–18`) as **Val-Unknown** (strictly for threshold calibration), and ~20% (`17–18`) as **Test-Unknown** (100% unseen until final evaluation).

### C. Model Architectures (`src/models/`)
All convolutional models share an identical 4-block 1D CNN stem (`BeatConvEncoder`: kernel sizes `[7, 5, 3, 3]`, BatchNorm1d, GELU, MaxPool1d, AdaptiveAvgPool1d, LayerNorm projection) followed by an L2-normalized $64$-d embedding and temperature-scaled ($\tau^{-1} = 8.0$) linear classification head:
1. **CNN-Only (`103.2K` params):** `base_channels=32`, `d_model=64`; averages per-beat CNN embeddings across $N$ beats.
2. **Parameter-Matched CNN (`138.2K` params):** `base_channels=40`, `max_channels=144`, `d_model=88`; matches the Hybrid CNN–Transformer capacity within **0.47% parameters** without attention layers.
3. **Transformer-Only (`46.6K` params):** Linear patch projection (`patch_size=15`, 12 patches/beat) + sinusoidal positional encoding + Transformer encoder + attention pooling.
4. **CNN-LSTM (`136.6K` params):** Identical 4-block CNN stem + LSTM across the $N$-beat sequence.
5. **Hybrid CNN–Transformer (Proposed, `138.9K` params):** Identical 4-block CNN stem (`h_cnn`) + scaled sinusoidal positional encoding (`0.1 * pe`) + 1-layer, 4-head pre-norm Transformer encoder (`dim_feedforward=128`, dropout `0.2`) with residual fusion $\mathbf{h} = \text{LayerNorm}(\mathbf{h}_{\text{cnn}} + \mathbf{h}_{\text{trans}})$ and hybrid mean+attention pooling $\frac{1}{2}(\bar{\mathbf{h}} + \mathbf{h}_{\text{attn}})$.

### D. Continuous Authentication Engine (`src/continuous_auth.py`)
At deployment, a sliding window ($W = 6.0\text{ s}$, step $\Delta t = 1.0\text{ s}$) extracts the latest $N = 5$ beats, computes embedding $\mathbf{z}_t$, and evaluates cosine similarity $\text{sim}_t = \mathbf{z}_t^\top \mathbf{e}_{\text{user}}$ against the `rec_0` enrolled template. An Exponential Moving Average (EMA) trust score is updated recursively:
$$S_t = \alpha \cdot \text{sim}_t + (1 - \alpha) \cdot S_{t-1}$$
Decision states transition across **Authenticated** ($S_t \ge \tau_{\text{cal}}$), **Uncertain** ($\tau_{\text{cal}} - 0.08 \le S_t < \tau_{\text{cal}}$), and **Locked** ($S_t < \tau_{\text{cal}} - 0.08$), where $\tau_{\text{cal}}$ is calibrated solely on `rec_1` and evaluated strictly on unseen `rec_2+`.

---

## III. Experimental Setup

- **Datasets (Verified Local Statistics):**
  1. **PhysioNet ECG-ID (`ecgiddb`):** 90 volunteers, 310 Lead-I recordings at `500 Hz` (`20.0 s` each, `103.33 min` total; `20` subjects spanning $\ge 2$ calendar dates). `Person_74` has only 1 recording and `Person_13` failed `r >= 0.70` correlation QC on `rec_1` (`0/30` beats retained), leaving **88 eligible multi-recording subjects** (`309` valid recordings, `7,556` beats; `4,543` unseen `rec_1+` test sequences).
  2. **PhysioNet PTB Healthy Controls (`ptbdb`):** 14 healthy multi-visit controls, 42 Lead-I recordings at `1000 Hz` (`97–120 s` each, `82.63 min` total; `7` spanning $\ge 2$ dates), yielding `5,183` beats and `3,308` unseen test sequences.
- **Training & Hardware:** All experiments executed on CPU (Windows 11, Intel Core i5-1235U, 7.73 GB RAM, PyTorch 2.14.0+cpu, 4 threads, `num_workers=0`) using AdamW (`lr=1e-3`, `weight_decay=1e-4`), CosineAnnealingLR, batch size `32`, max `20` epochs (early stopping patience `6`), and class-balanced sampling over 5 seeds (`42–46`).
- **Pre-Registered Statistical Plan (`docs/PREREGISTRATION.md`):** Primary Holm-Bonferroni family ($m = 2$) tests Hybrid CNN–Transformer vs. Parameter-Matched CNN on ECG-ID Rank-1 and EER (`p_holm < 0.05` required on both, plus non-inferiority on PTB). Subject-level cluster bootstrap ($B = 1000$) computes 95% CIs.

---

## IV. Results and Discussion

### A. Cross-Session Identification & Verification (5 Seeds: 42–46)
*(Source: `results/tables/multiseed_summary.md`)*

| Dataset | Model | Params | Rank-1 (%) Mean ± SD | Subject 95% CI | Verif EER (%) Mean ± SD | Multi-Day R1 (%) | Comparison Scope / $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ECG-ID** | Transformer-Only | 46,617 | 56.29 ± 5.69 | [45.67, 66.18] | 11.28 ± 2.34 | 37.17 ± 8.91 | Exploratory ($p=0.0005 / 0.0062$) |
| **ECG-ID** | CNN-LSTM | 136,568 | 73.20 ± 1.09 | [59.48, 85.90] | 6.72 ± 0.93 | 49.96 ± 0.95 | Exploratory ($p=0.0007 / 0.0034$) |
| **ECG-ID** | CNN-Only | 103,160 | 77.58 ± 3.62 | [67.81, 88.88] | 5.41 ± 0.49 | 61.06 ± 7.03 | Exploratory ($p=0.1215 / 0.1403$) |
| **ECG-ID** | **CNN-Param-Matched** | 138,216 | **80.43 ± 2.10** | [68.75, 90.17] | **4.83 ± 0.76** | **66.21 ± 5.94** | Reference |
| **ECG-ID** | **CNN-Transformer** | 138,873 | 75.34 ± 2.06 | [59.90, 87.34] | 5.80 ± 0.48 | 57.70 ± 4.68 | **Primary ($p_{\text{holm}} = 0.0332 / 0.0105$)** |
| **PTB** | CNN-Only | 98,350 | 90.02 ± 3.14 | [73.18, 99.92] | 3.13 ± 0.58 | 82.70 ± 5.37 | Exploratory ($p=0.2614 / 0.3920$) |
| **PTB** | CNN-Param-Matched | 133,406 | **91.92 ± 3.02** | [79.74, 99.64] | 3.77 ± 1.51 | **86.14 ± 4.92** | Reference |
| **PTB** | **CNN-Transformer** | 134,063 | 89.93 ± 2.22 | [72.56, 99.94] | **2.60 ± 0.26** | 82.58 ± 3.84 | Exploratory ($p=0.1815 / 0.1646$) |

**Key Empirical Finding:** Under default single-session 20 s enrolment (`N = 5` beats, `20` epochs, no augmentation), the Hybrid CNN–Transformer strongly outperforms standalone `Transformer-Only` (`+19.05%` Rank-1) and `CNN-LSTM` (`+2.14%` Rank-1), and achieves the **lowest cross-session EER on PTB (`2.60 ± 0.26%`)**. However, against the equal-capacity **Parameter-Matched CNN**, the hybrid model scores lower on ECG-ID (`75.34%` vs. `80.43%`, $p_{\text{holm}} = 0.0332$; `5.80%` vs. `4.83%` EER, $p_{\text{holm}} = 0.0105$). Thus, prior to Phase B/C equal-budget hyperparameter tuning and longer-window ($N \in \{5, 10, 20\}$) + augmentation evaluation, the pre-registered positive-result criterion is **not yet met** on short 20 s ECG-ID sessions.

### B. Fixed-Partition Open-Set Recognition & Variance Decomposition
*(Source: `results/tables/open_set_variance.md`; 5 fixed folds `k0–k4` × 3 seeds = 15 runs/model completed)*

| Model | Partitions | Total Runs | Known Rank-1 (%) | Open-Set EER (%) | Partition SD (%) | Seed SD (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CNN-Only | 5 | 15 | 78.94 ± 5.01 | 27.05 ± 4.22 | 3.17 | 3.59 |
| **CNN-Param-Matched** | 5 | 15 | **80.41 ± 4.22** | **25.76 ± 4.35** | 3.92 | **2.84** |
| CNN-Transformer | 5 | 15 | 77.10 ± 6.33 | 26.61 ± 5.71 | 5.19 | 3.65 |

When training subjects (`52–54`) and test-unknown impostors (`17–18`) are strictly disjoint across all 5 fixed partitions (`k0–k4`), open-set EER rises from `~5–6%` (closed-set verification) to `25.76%–27.05%`, with subject-partition variance reaching `5.19%` for CNN–Transformer.

### C. Multi-Sequence Score Fusion (`k = 1, 3, 5, 10` Consecutive Sequences)
*(Source: `results/tables/score_fusion.md`; runs with score-fusion telemetry enabled)*

| Dataset | Protocol | Model | `k=1` EER (%) | `k=3` EER (%) | `k=5` EER (%) | `k=10` EER (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **ECG-ID** | `cross_session` (`n=2`) | CNN-Only | 5.12 ± 0.60 | 5.01 ± 0.54 | 4.97 ± 0.48 | 4.76 ± 0.49 |
| **ECG-ID** | `cross_session` (`n=2`) | CNN-Param-Matched | 4.99 ± 1.48 | 4.88 ± 1.51 | 4.75 ± 1.52 | 4.59 ± 1.56 |
| **ECG-ID** | `cross_session` (`n=2`) | CNN-Transformer | 5.92 ± 0.81 | 5.80 ± 0.80 | 5.75 ± 0.96 | 5.49 ± 1.17 |
| **PTB** | `cross_session` (`n=2`) | **CNN-Transformer** | **2.75 ± 0.38** | **2.69 ± 0.41** | **2.63 ± 0.35** | **2.50 ± 0.25** |

Averaging similarity scores over $k = 10$ consecutive sequences consistently lowers verification EER across every architecture (`2.75% -> 2.50%` on PTB CNN-Transformer).

### D. Continuous Authentication Quantification (`n = 41` Multi-Visit Subjects)
*(Source: `results/tables/continuous_auth_benchmark.md`; `rec_0` enroll, `rec_1` calibrate, unseen `rec_2+` evaluate across 3 seeds)*

| EMA $\alpha$ | `rec_1` Threshold | Subjects | Genuine Auth (%) | False Lock (%) | Intruder Lock Rate (%) | Time-to-Flag (s) | Time-to-Lock (s) | Post-Takeover Accept (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.20 | 0.339 | `n=41` | **96.23 ± 0.71** | **3.26 ± 0.70** | 84.55 ± 1.41 | 6.62 ± 0.38 | 7.63 ± 0.26 | 35.97 ± 1.88 |
| **0.35** | 0.339 | `n=41` | 95.93 ± 0.77 | 3.54 ± 0.87 | 84.55 ± 1.41 | 4.77 ± 0.26 | 5.16 ± 0.17 | 27.02 ± 2.30 |
| 0.50 | 0.339 | `n=41` | 95.49 ± 0.47 | 3.71 ± 0.85 | **86.99 ± 3.73** | **4.04 ± 0.21** | **4.36 ± 0.19** | **23.72 ± 1.86** |

---

## V. Limitations and Ongoing Phase B/C Extensions

1. **Pending Equal-Budget Tuning & Longer Windows (Phase B/C):** Current results use fixed default hyperparameters (`N = 5`, `20` epochs, no augmentation). Equal-budget 20-trial random search on the held-out 20-subject tuning cohort (`experiments/splits/tuning_cohort.json`), $N \in \{5, 10, 20\}$ sequence lengths, and data augmentation—evaluated on the locked 68-subject final cohort—are defined in `docs/PREREGISTRATION.md` (Phase B/C).
2. **Completed 5-Fold Open-Set Matrix:** All 5 fixed folds (`k0–k4` × 3 seeds = 45 open-set runs) are now complete.
3. **Resting Clinical Recordings & Simulated Drift:** ECG-ID and PTB comprise resting Lead-I recordings; simulated Gaussian noise, baseline wander, and heart-rate warping do not replace ambulatory wearable trials. The Streamlit dashboard is an academic replay prototype, not a medical or security-certified product.

---

## References

[1] A. K. Jain, K. Nandakumar, and A. Ross, "50 years of biometric research: Accomplishments, challenges, and opportunities," *Pattern Recognit. Lett.*, vol. 79, pp. 80–105, 2016.  
[2] I. Odinaka et al., "ECG biometric recognition: A comparative analysis," *IEEE Trans. Inf. Forensics Security*, vol. 7, no. 6, pp. 1812–1824, Dec. 2012.  
[3] S. A. Israel et al., "ECG to identify individuals," *Pattern Recognit.*, vol. 38, no. 1, pp. 133–142, Jan. 2005.  
[4] J. R. Pinto, J. S. Cardoso, and A. Lourenço, "Evolution, current challenges, and future possibilities in ECG biometrics," *IEEE Access*, vol. 6, pp. 34746–34776, 2018.  
[5] A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. ICLR*, 2021.  
[6] T. Lugovaya, "Biometric human identification based on electrocardiogram," Master's thesis, Electrotechnical Univ. LETI, St. Petersburg, Russia, 2005 (PhysioNet ECG-ID Database).  
[7] R. Bousseljot, D. Kreiseler, and A. Schnabel, "Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet," *Biomed. Tech.*, vol. 40, no. s1, pp. 317–318, 1995 (PhysioNet PTB Diagnostic ECG Database).  
[8] J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm," *IEEE Trans. Biomed. Eng.*, vol. BME-32, no. 3, pp. 230–236, Mar. 1985.  
[9] A. Vaswani et al., "Attention is all you need," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 5998–6008.  
[10] S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.
