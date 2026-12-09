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
