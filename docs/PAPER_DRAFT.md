# Spatio-Temporal Feature Extraction Using CNN-Transformers for Continuous ECG Biometric Recognition

**Project ID:** BT0269 | **Target Venue:** SCOPUS-Indexed Journal | **SDG Alignment:** Goal 3 (Good Health and Well-Being)  
**Guide:** Mr. Ankit Verma | **Department of Computer Science & Engineering**

---

## Abstract

Electrocardiogram (ECG)-based biometric recognition offers strong resistance against presentation spoofing because cardiac electrical activity is intrinsic and difficult to replicate. However, practical deployment is hindered by *temporal drift*—natural variations in P-QRS-T morphology and heart rate caused by stress, physical activity, fatigue, and recording-session shifts. Convolutional Neural Networks (CNNs) extract fine-grained morphological features within individual heartbeats but do not model long-range inter-beat dynamics, whereas standalone sequence or Transformer models without convolutional inductive bias can miss local waveform detail. We present a lightweight hybrid CNN-Transformer framework that combines a per-beat 1D CNN stem with sinusoidal positional encoding, multi-head self-attention across consecutive heartbeat sequences ($N = 5$), and attention pooling to generate compact L2-normalized embeddings for both closed-set identification and continuous open-set verification. Evaluated under strict recording/session-wise splits on the PhysioNet ECG-ID database (`ecgiddb`), the proposed framework also powers a real-time sliding-window continuous authentication prototype using Exponential Moving Average (EMA) trust-score smoothing.

---

## I. Methodology

### A. Preprocessing & Quality Control (`src/preprocess.py`)
Raw single-lead (Lead I) ECG waveforms are resampled via polyphase filtering to a uniform sampling rate of $f_s = 250\text{ Hz}$ and filtered using a zero-phase 4th-order Butterworth bandpass filter ($0.5\text{--}40.0\text{ Hz}$) to suppress baseline wander and high-frequency electromyographic noise (with an optional 50/60 Hz IIR notch filter). R-peaks are localized using a Pan-Tompkins-style pipeline (5–15 Hz QRS bandpass, first-order differentiation, squaring, 150 ms moving-window integration, adaptive peak thresholding with a 300 ms refractory period, and local apex refinement). Heartbeats are segmented over $[-280\text{ ms}, +440\text{ ms}]$ ($L = 180$ samples @ 250 Hz), filtered by RR-interval bounds ($300\text{--}2000\text{ ms}$), amplitude sanity checks, and Pearson correlation ($\ge 0.70$) against the per-recording median beat, and individually z-score normalized.

### B. Session-Wise Sequence Construction (`src/dataset.py`)
To prevent beat-level data leakage, consecutive valid beats within each recording are grouped into spatio-temporal sequences $\mathbf{X} \in \mathbb{R}^{N \times L}$ ($N = 5$ beats by default) without crossing recording boundaries. All dataset splits strictly isolate later recordings from training and validation:
1. **Closed-Set Identification:** For subjects with $\ge 3$ recordings, earlier recordings form the training set, the penultimate recording forms validation, and the final recording forms the unseen test set. For subjects with 2 recordings, Recording 1 is split temporally with a 2-beat purge gap into `[train | purge | val]`, keeping Recording 2 strictly unseen for testing.
2. **Open-Set Verification:** Subjects are partitioned disjointly (70% known / 15% validation-unknown / 15% test-unknown). Enrolled templates are computed from Recording 1 and evaluated against later probe recordings from both known subjects (genuine) and unseen unknown subjects (impostors).
3. **Temporal Drift Evaluation:** Real cross-recording/date-gap performance is measured alongside controlled simulated perturbations (additive Gaussian noise at 20/15/10 dB SNR, sinusoidal baseline wander, and heart-rate time-warping $\times 0.9, \times 1.1$, explicitly reported as simulated).

### C. Hybrid CNN-Transformer Architecture (`src/models/cnn_transformer.py`)
Given $\mathbf{X} \in \mathbb{R}^{B \times N \times L}$:
1. **Local Morphological Encoder (`BeatConvEncoder`):** A configurable 1D CNN (`cnn_depth` = 3 blocks of Conv1d–BatchNorm–GELU–MaxPool1d, followed by global average pooling and LayerNorm projection) maps each beat independently to $\mathbf{h}_t \in \mathbb{R}^{d_{\text{model}}}$ ($d_{\text{model}} = 64$).
2. **Temporal Positional Encoding:** Deterministic sinusoidal positional encodings preserve beat ordering across the $N$-beat window.
3. **Inter-Beat Self-Attention:** A 2-layer, 4-head Transformer encoder models inter-beat rhythm consistency and down-weights transient morphological deviations.
4. **Attention Pooling & Metric Head:** Learnable attention pooling aggregates the sequence into an L2-normalized embedding $\mathbf{z} \in \mathbb{R}^{64}$ with configurable Softmax or ArcFace ($s = 16.0, m = 0.25$) training heads.

### D. Continuous Authentication Engine (`src/continuous_auth.py`)
During continuous deployment, a sliding window ($W = 6\text{ s}$, step $\Delta t = 1\text{ s}$) extracts recent beats, computes the cosine similarity $\text{sim}_t = \mathbf{z}_t^\top \mathbf{e}_{\text{user}}$ against the enrolled template, and updates an Exponential Moving Average trust score:
$$S_t = \alpha \cdot \text{sim}_t + (1 - \alpha) \cdot S_{t-1}$$
System state transitions across **Authenticated** ($S_t \ge \tau$), **Uncertain** ($\tau - \delta \le S_t < \tau$), and **Locked** ($S_t < \tau - \delta$), where $\tau$ is calibrated at the validation Equal Error Rate (EER) operating point.

---

## II. Experimental Setup

- **Hardware & Runtime:** All models are trained and benchmarked strictly on CPU (Windows 11, Intel Core i5-1235U, 7.73 GB RAM, PyTorch 2.14.0+cpu, `num_workers=0`, 4 CPU threads) using `float32` cached arrays.
- **Optimization:** Identical hyperparameters across all baselines (`CNN-Only`, `Transformer-Only`, `CNN-LSTM`, and `CNN-Transformer`): AdamW ($\text{lr}=10^{-3}$, weight decay $10^{-4}$), CosineAnnealingLR, batch size 32, 25 epochs (early stopping patience 6), class-balanced sampling, fixed seed 42.
- **Dataset:** PhysioNet ECG-ID (`ecgiddb`) — _insert exact verified numbers from `data/download.py` output or Table 1 below_.

---

## III. Results (Populated Strictly From Verified JSON Outputs)

> **Note:** Populate the placeholders below directly from `results/tables/*.md` generated by `python tools/make_tables.py` after running full training on all 90 subjects. Smoke-test runs (`max_subjects=12`, `epochs=2`) verify pipeline correctness only and should not be reported as final SCOPUS benchmark numbers.

### Table I: Model Comparison (Full Cohort)
_See `results/tables/baseline_comparison.md` once full runs complete._

| Model | Params | Latency (ms/seq) | Rank-1 Acc (%) | Rank-5 Acc (%) | Verif EER (%) | Open-Set EER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CNN-Only | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` |
| Transformer-Only | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` |
| CNN-LSTM | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` |
| **CNN-Transformer (Proposed)** | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` | `[from JSON]` |

### Table II: Ablation & Drift Robustness
_Generated automatically by `tools/make_tables.py` into `results/tables/ablation_study.md` and `results/tables/drift_robustness.md`._

---

## IV. Limitations & Future Work

1. **Cohort & Session Intervals:** PhysioNet ECG-ID contains 90 subjects with relatively short 20-second resting Lead-I recordings; many recording pairs were acquired on the same day while a subset spans weeks/months. Cross-recording evaluation therefore captures short-to-medium session shift rather than multi-year physiological aging.
2. **Simulated vs. Real Physiological Stress:** Controlled noise, baseline wander, and heart-rate scaling perturbations are synthetic approximations of motion artifacts and exercise-induced drift, and are explicitly labeled as simulated.
3. **Resting Single-Lead Scope:** Current evaluation does not cover clinical arrhythmias or ambulatory multi-lead wearables, and the Streamlit dashboard replays recorded signals rather than interfacing with medical hardware.
4. **Academic Prototype Disclaimer:** Not intended for clinical diagnosis or production security access control.
