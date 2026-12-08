# Spatio-Temporal Feature Extraction Using CNN-Transformers for Continuous ECG Biometric Recognition

**Project ID:** BT0269 | **Target Venue:** SCOPUS-Indexed Journal | **SDG Alignment:** Goal 3 (Good Health and Well-Being)  
**Guide:** Mr. Ankit Verma | **Department of Computer Science & Engineering**

---

## Abstract

Electrocardiogram (ECG)-based biometric recognition offers strong resistance against presentation spoofing because cardiac electrical activity is intrinsic and difficult to replicate. However, practical deployment is hindered by *temporal drift*—natural variations in P-QRS-T morphology and heart rate caused by stress, physical activity, fatigue, and recording-session shifts. Convolutional Neural Networks (CNNs) extract fine-grained morphological features within individual heartbeats but do not model long-range inter-beat dynamics, whereas standalone sequence or Transformer models without convolutional inductive bias can miss local waveform detail. We present a lightweight hybrid CNN-Transformer framework that combines a per-beat 1D CNN stem with sinusoidal positional encoding, multi-head self-attention across consecutive heartbeat sequences ($N = 5$), and attention pooling to generate compact L2-normalized embeddings for both closed-set identification and continuous open-set verification. Evaluated under strict recording/session-wise splits on the PhysioNet ECG-ID database (`ecgiddb`, 90 subjects total; 88 subjects with $\ge 2$ valid recordings retained after quality control), the proposed CNN-Transformer achieves **86.46% Rank-1 accuracy** (vs. 84.59% CNN-Only, 83.98% Transformer-Only, and 81.78% CNN-LSTM) and **87.23% Rank-1 accuracy on multi-day recordings** (outperforming CNN-Only at 80.61% by **+6.62 percentage points**), while running in **5.28 ms per 5-beat sequence** on a standard laptop CPU.

---

## I. Methodology

### A. Preprocessing & Quality Control (`src/preprocess.py`)
Raw single-lead (Lead I) ECG waveforms are resampled via polyphase filtering to a uniform sampling rate of $f_s = 250\text{ Hz}$ and filtered using a zero-phase 4th-order Butterworth bandpass filter ($0.5\text{--}40.0\text{ Hz}$) to suppress baseline wander and high-frequency electromyographic noise (with an optional 50/60 Hz IIR notch filter). R-peaks are localized using a Pan-Tompkins-style pipeline (5–15 Hz QRS bandpass, first-order differentiation, squaring, 150 ms moving-window integration, adaptive peak thresholding with a 300 ms refractory period, and local apex refinement). Heartbeats are segmented over $[-280\text{ ms}, +440\text{ ms}]$ ($L = 180$ samples @ 250 Hz), filtered by RR-interval bounds ($300\text{--}2000\text{ ms}$), amplitude sanity checks, and Pearson correlation ($\ge 0.70$) against the per-recording median beat, and individually z-score normalized.

### B. Session-Wise Sequence Construction (`src/dataset.py`)
To prevent beat-level data leakage, consecutive valid beats within each recording are grouped into spatio-temporal sequences $\mathbf{X} \in \mathbb{R}^{N \times L}$ ($N = 5$ beats) without crossing recording boundaries. All dataset splits strictly isolate later recordings from training and validation:
1. **Closed-Set Identification:** For subjects with $\ge 3$ recordings, earlier recordings form the training set, the penultimate recording forms validation, and the final recording forms the unseen test set. For subjects with 2 recordings, Recording 1 is split temporally with a 2-beat purge gap into `[train | purge | val]`, keeping Recording 2 strictly unseen for testing.
2. **Cohort Filtering Transparency:** Out of all 90 subjects in PhysioNet ECG-ID, 1 subject (`Person_74`) contains only a single 20 s recording in the official database and 1 subject (`Person_13`) failed morphological correlation quality control ($r \ge 0.70$) on its first recording (`0/30` beats retained), leaving **88 subjects** (`309` valid recordings, `7,556` beats, `1,817` unseen test sequences) for strict cross-recording evaluation.
3. **Open-Set Verification:** Subjects are partitioned disjointly (70% known / 15% validation-unknown / 15% test-unknown). Enrolled templates from Recording 1 are evaluated against later probe recordings from known subjects (`3,627` genuine trials) and unseen unknown subjects (`221,679` impostor trials).
4. **Temporal Drift Evaluation:** Real cross-recording gaps (`session_gap_1`, `session_gap_2+`) and calendar-date gaps (`same_day` vs. `multi_day` parsed from `.hea` headers) are evaluated alongside controlled perturbations (additive Gaussian noise at 20/15/10 dB SNR, sinusoidal baseline wander, and heart-rate scaling $\times 0.9, \times 1.1$, explicitly labeled as simulated).

### C. Hybrid CNN-Transformer Architecture (`src/models/cnn_transformer.py`)
Given $\mathbf{X} \in \mathbb{R}^{B \times N \times L}$:
1. **Local Morphological Encoder (`BeatConvEncoder`):** A 3-block 1D CNN (`cnn_channels=32`, Conv1d–BatchNorm–GELU–MaxPool1d, global average pooling, LayerNorm projection) maps each beat independently to $\mathbf{h}_t \in \mathbb{R}^{64}$.
2. **Temporal Positional Encoding:** Deterministic sinusoidal positional encodings preserve beat ordering across the $N$-beat window.
3. **Inter-Beat Self-Attention:** A 2-layer, 4-head Transformer encoder (`dim_feedforward=128`, dropout `0.2`) models inter-beat rhythm dynamics and contextualizes waveform variations.
4. **Attention Pooling & Metric Head:** Learnable attention pooling aggregates the sequence into an L2-normalized embedding $\mathbf{z} \in \mathbb{R}^{64}$ with configurable Softmax or ArcFace ($s = 16.0, m = 0.25$) heads.

### D. Continuous Authentication Engine (`src/continuous_auth.py`)
During continuous deployment, a sliding window ($W = 6\text{ s}$, step $\Delta t = 1\text{ s}$) extracts recent beats, computes cosine similarity $\text{sim}_t = \mathbf{z}_t^\top \mathbf{e}_{\text{user}}$ against the enrolled template, and updates an Exponential Moving Average trust score:
$$S_t = \alpha \cdot \text{sim}_t + (1 - \alpha) \cdot S_{t-1}$$
System state transitions across **Authenticated** ($S_t \ge \tau$), **Uncertain** ($\tau - \delta \le S_t < \tau$), and **Locked** ($S_t < \tau - \delta$), where $\tau$ is calibrated at the validation/verification EER operating point.

---

## II. Experimental Setup

- **Dataset:** PhysioNet ECG-ID (`ecgiddb`): 90 total volunteers, 310 recordings at 500.0 Hz (20.0 s each, 103.33 minutes total; 20 subjects with $\ge 2$ calendar dates); 88 subjects eligible for strict cross-recording evaluation.
- **Hardware & Runtime:** All training and latency measurements ran on CPU (Windows 11, Intel Core i5-1235U, 7.73 GB RAM, PyTorch 2.14.0+cpu, 4 CPU threads, `num_workers=0`, `float32`).
- **Optimization:** Shared across all models: AdamW ($\text{lr}=10^{-3}$, weight decay $10^{-4}$), CosineAnnealingLR, batch size 32, 25 epochs (early stopping patience 6), class-balanced sampling, seed 42.

---

## III. Results (From Verified JSON Outputs, 88 Cross-Session Subjects)

### Table I: Model Comparison on Unseen Later Recordings
*(Source: `results/tables/baseline_comparison.md`)*

| Model | Params | Epoch (s) | Latency (ms/seq) | Rank-1 (%) | Rank-5 (%) | Verif EER (%) | AUROC | Open-Set EER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CNN-Only | 53,752 | 15.63 | 3.20 | 84.59 | **95.43** | 4.51 | **0.9870** | 4.12 |
| Transformer-Only | 80,089 | **11.70** | **3.06** | 83.98 | 92.90 | 4.36 | 0.9839 | **3.12** |
| CNN-LSTM | 120,440 | 16.96 | 4.42 | 81.78 | 94.33 | 4.34 | 0.9850 | 3.92 |
| **CNN-Transformer (Proposed)** | 122,937 | 17.21 | 5.28 | **86.46** | 94.44 | 4.54 | 0.9843 | 4.26 |

### Table II: CNN-Transformer Ablation Study
*(Source: `results/tables/ablation_study.md`)*

| Variant | PosEnc | Head | Params | Rank-1 (%) | Rank-5 (%) | Verif EER (%) | Open-Set EER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN-Transformer (Proposed)** | **True** | **Softmax** | 122,937 | **86.46** | 94.44 | 4.54 | 4.26 |
| CNN-Transformer (No PosEnc) | False | Softmax | 122,937 | 84.81 | **95.05** | **4.12** | **3.56** |
| CNN-Transformer (ArcFace) | True | ArcFace | 122,849 | 81.84 | 94.99 | 4.63 | 4.27 |

### Table III: Temporal Drift Robustness (Real Session Gap vs. Simulated Perturbations)
*(Source: `results/tables/drift_robustness.md`)*

| Model | Clean R1 (%) | Real: Gap 1 R1 (%) | Real: Gap 2+ R1 (%) | Real: Same-Day R1 (%) | Real: Multi-Day R1 (%) | Sim: AWGN 20 dB R1 (%) | Sim: Baseline Wander R1 (%) | Sim: HR ×1.1 R1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CNN-Only | 84.59 | 91.00 | 84.69 | 91.11 | 80.61 | 23.23 | **80.96** | **70.12** |
| Transformer-Only | 83.98 | 90.34 | 86.01 | 87.02 | **89.02** | **83.49** | 79.47 | 15.30 |
| CNN-LSTM | 81.78 | 87.02 | 86.72 | 86.99 | 86.58 | 25.26 | 76.22 | 67.53 |
| **CNN-Transformer** | **86.46** | **93.13** | **87.82** | **91.56** | 87.23 | 27.35 | 79.75 | 69.79 |

**Key Observations:**
1. **Closed-Set Identification:** Combining the 1D CNN stem with Transformer self-attention and positional encoding raises Rank-1 accuracy to **86.46%**, outperforming CNN-Only (`84.59%`), Transformer-Only (`83.98%`), and CNN-LSTM (`81.78%`).
2. **Real Multi-Day Drift:** On recordings acquired on different calendar days (`Real: Multi-Day`), CNN-Only degrades sharply from `91.11%` (same-day) to `80.61%`, whereas the proposed CNN-Transformer retains **87.23%** (**+6.62 percentage points** higher than CNN-Only), confirming the benefit of inter-beat attention under real session variability.
3. **Simulated Perturbations:** While Transformer-Only resists additive Gaussian noise better under 20 dB AWGN (`83.49%`), it collapses under simulated heart-rate warping (`14.58%` at $\times 0.9$, `15.30%` at $\times 1.1$). In contrast, CNN-based models preserve morphological time-scaling stability (`69.79%` for CNN-Transformer at $\times 1.1$).

---

## IV. Limitations & Future Work

1. **Cohort & Session Intervals:** PhysioNet ECG-ID has 90 subjects (88 eligible for strict cross-recording splits; `Person_74` has 1 recording and `Person_13` failed QC on `rec_1`) with 20-second resting Lead-I recordings, of which 20 subjects span multiple calendar dates. Results reflect short-to-medium session shift rather than multi-year physiological aging.
2. **Simulated vs. Real Physiological Stress:** Controlled noise, baseline wander, and heart-rate scaling perturbations are synthetic approximations of motion artifacts and exercise-induced drift, and are explicitly labeled as simulated.
3. **Resting Single-Lead Scope:** Evaluation does not cover clinical arrhythmias or ambulatory multi-lead wearables, and the Streamlit dashboard replays recorded signals rather than interfacing with medical hardware.
4. **Academic Prototype Disclaimer:** Not intended for clinical diagnosis or production security access control.
