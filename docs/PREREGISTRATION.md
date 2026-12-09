# Pre-Registration: Fair Evaluation & Architectural Comparison of Hybrid CNN–Transformer ECG Biometrics

**Date:** 2026-12-09 (committed prior to any Phase A/B/C runs or hyperparameter sweeps)  
**Repository:** `SN731/ECG-biometric-detection` | **Project ID:** BT0269  
**Baseline Anchor (Leak-Free 3-Seed Cross-Session on ECG-ID prior to Phase A/B):**
- Parameter-Matched CNN (`138,216` params): `81.03 ± 1.04%` Rank-1, `4.73 ± 0.13%` EER
- Hybrid CNN–Transformer (`138,873` params): `76.20 ± 1.55%` Rank-1, `5.72 ± 0.33%` EER
- CNN-Only (`103,160` params): `76.93 ± 4.35%` Rank-1, `5.60 ± 0.41%` EER

---

## 1. Pre-Registered Definition of a "Positive Result"

The hybrid **CNN–Transformer** hypothesis will be declared **CONFIRMED (Positive Result)** **if and only if ALL FOUR criteria hold simultaneously** after equal-budget hyperparameter tuning (selected strictly on validation data) and multi-seed evaluation:

1. **Primary Rank-1 Criterion (ECG-ID Cross-Session):** Across **5 random seeds (`42, 43, 44, 45, 46`)**, the tuned Hybrid CNN–Transformer achieves a strictly higher mean closed-set Rank-1 identification accuracy than the tuned Parameter-Matched CNN on unseen later recordings (`rec_1+`), with **Holm-Bonferroni corrected `p < 0.05`** (paired test across seeds and/or subject-level cluster bootstrap confidence interval excluding zero difference).
2. **Primary EER Criterion (ECG-ID Cross-Session):** Across the same **5 seeds (`42–46`)**, the Hybrid CNN–Transformer achieves a strictly lower mean verification Equal Error Rate (EER) than the Parameter-Matched CNN on unseen later recordings, with **Holm-Bonferroni corrected `p < 0.05`**.
3. **Secondary Dataset Non-Inferiority (PTB Healthy Controls):** On PhysioNet PTB Healthy Controls (`ptbdb`, 14 multi-visit subjects, 5 seeds `42–46`), the Hybrid CNN–Transformer is **not worse** than the Parameter-Matched CNN on either Rank-1 accuracy or verification EER (no statistically significant degradation at Holm-corrected `p < 0.05`, and point estimate within non-inferiority margin or superior).
4. **Fair Parameter Parity:** All compared architectures (CNN-Param-Matched, CNN-LSTM, Hybrid CNN–Transformer) remain within **±5% trainable parameter count** of each other after any hyperparameter search.

If **any** of criteria (1)–(4) is not met, the outcome will be reported explicitly as **"Pre-registered criterion NOT met"** (negative or inconclusive result) in `results/RESULTS_SUMMARY.md`, `README.md`, and all comparison tables—without modifying metrics, dataset splits, or hypotheses post hoc.

---

## 2. Locked Experimental Rules

- **Zero Test Leakage:** Hyperparameter tuning (equal budget, e.g., 20 random-search trials per architecture) selects solely on **validation loss / validation Rank-1 / validation EER** inside the training/validation split (`rec_0` or `val_unknown`). Test recordings (`rec_1+` / `rec_2+` / `test_unknown`) are evaluated once per selected configuration.
- **Full Transparency Logging:** Every sweep trial (hyperparameters, seed, validation score, parameter count) is appended to `results/sweeps/*.jsonl`. Zero trials deleted, zero best-seed cherry-picking, zero subjects dropped beyond documented QC rules (`Person_74` single recording, `Person_13` `rec_1` `0/30` QC beats).
- **Fixed Open-Set Partitions:** Open-set evaluation uses 5 fixed subject-disjoint splits committed under `experiments/splits/open_set_k{0..4}.json` across 3 seeds (`42, 43, 44`), reporting partition SD and seed SD separately.
- **Continuous Authentication Isolation:** Threshold is calibrated strictly on `rec_1` (or validation slice), and continuous stream evaluation runs strictly on `rec_2+` across `>= 3` seed checkpoints (`mean ± SD`).
- **Cluster Bootstrap & Multiple Comparisons:** Subject-level cluster bootstrap (resampling subjects with replacement, `B = 1000`) computes 95% CIs; Holm-Bonferroni correction adjusts `p`-values across all pairwise comparisons.

---

## 3. Dated Addendum (2026-12-09 — Committed Before Phase B Sweeps)

This addendum locks the tuning/evaluation separation, primary statistical family, and continuous-authentication reporting rules prior to any Phase B hyperparameter sweep or model selection:

1. **Primary Holm Family vs. Exploratory Comparisons:**
   - **Primary Holm Family ($m = 2$):** `{Hybrid CNN–Transformer vs. Parameter-Matched CNN on Rank-1 (ECG-ID), Hybrid CNN–Transformer vs. Parameter-Matched CNN on EER (ECG-ID)}`. Holm-Bonferroni correction applies strictly across these 2 pre-registered primary tests (`p_holm < 0.05` required on both).
   - **Exploratory Comparisons:** All other pairwise contrasts (e.g., vs. CNN-Only, CNN-LSTM, Transformer-Only, open-set folds, PTB secondary dataset, $N$-beat / augmentation ablations) are explicitly labeled **Exploratory** in all tables.

2. **Strict 20 / 68 Tuning vs. Final Evaluation Cohort Split (`experiments/splits/tuning_cohort.json`):**
   - A fixed, seeded (`seed = 42`) **Tuning Cohort** of **20 ECG-ID subjects** (all with $\ge 2$ valid recordings) is held out exclusively for hyperparameter search. All tuning trials train on those 20 subjects' `rec_0` and evaluate solely on their later recordings (`rec_1+`).
   - The remaining **68 ECG-ID subjects** form the **Final Evaluation Cohort** and are **never touched** during tuning or model selection.
   - Once each architecture's winning configuration is frozen from the 20-subject tuning cohort, all models are trained and evaluated across **5 seeds (`42, 43, 44, 45, 46`)** on the **68-subject final cohort**.
   - Earlier 88-subject Phase A numbers are explicitly marked as superseded by the leak-free 68-subject final evaluation cohort once Phase B/D completes.
   - **PTB Healthy Controls (`ptbdb`):** Evaluated using the ECG-ID-selected configurations **without re-tuning on PTB**.

3. **Equal-Budget Random Search & Selection Metric:**
   - Every architecture (`cnn_only`, `cnn_param_matched`, `cnn_lstm`, `transformer_only`, `cnn_transformer`) receives **exactly 20 random-search trials** over the **same shared hyperparameter space** (`lr`, `weight_decay`, `dropout`, `batch_size`, `epochs`, `loss`, `augmentation on/off`) plus an **architecture-specific search space** of equal size/effort.
   - **Locked Selection Metric:** $\text{Score} = \text{Rank-1 (\%)} - \text{EER (\%)}$ on the 20-subject tuning cohort's `rec_1+` recordings. Every trial is logged to `results/sweeps/*.jsonl`.

4. **Continuous Authentication Reporting (`n = 41`):**
   - Continuous authentication (`rec_0` enroll $\to$ `rec_1` threshold calibration $\to$ `rec_2+` test across $\ge 3$ seed checkpoints) reports **subject-level cluster bootstrap 95% CIs** in addition to seed `mean ± SD`, explicitly stating **`n = 41`** multi-visit subjects.

