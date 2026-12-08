# Dataset Card: ECG Biometric Evaluation Datasets

## 1. Primary Dataset: PhysioNet ECG-ID Database (`ecgiddb`)

- **Source:** PhysioNet ([ECG-ID Database](https://physionet.org/content/ecgiddb/1.0.0/))
- **Subjects:** 90 individuals (`Person_01` through `Person_90`), 310 total recordings (typically 2–20 recordings per subject; each ~20 seconds).
- **Sampling Rate & Channels:** 500 Hz native sampling rate; 2 signals per record (`lead I` filtered and raw). Our pipeline uses `lead_index=0` (configurable) and resamples all datasets to **250 Hz** (`data.target_fs`).
- **Beat Window Convention:** `window_before_ms = 400.0` (100 samples @ 250 Hz, equivalent to 200 samples @ 500 Hz in the prototype) and `window_after_ms = 800.0` (200 samples @ 250 Hz, equivalent to 400 samples @ 500 Hz). At elevated heart rates (>75 bpm), the 800 ms post-R window can partially overlap the subsequent QRS complex; `ecgbio.data.preprocess.extract_beats` logs the exact `next_r_overlap_count` per recording.

### Session Definition Rules (`data.session_definition`)

Because ECG-ID recordings per subject vary widely in count and acquisition interval—many subjects have only two recordings taken on the **same day** or within short intervals, while a smaller subset spans weeks/months—we support two explicit, reproducible session rules in [adapters.py](file:///C:/Users/user1/Desktop/ECG-biometric-detection/ecgbio/data/adapters.py):

1. **`recording_index` (Default):** Recordings within each `Person_XX` directory are sorted numerically by recording index (`rec_1`, `rec_2`, `rec_3`, ...) and mapped to `session_A`, `session_B`, `session_C`, etc.
   - *Important Limitation:* Under `recording_index`, `session_A` vs `session_B` tests **cross-recording / short-term session shift** rather than guaranteed multi-week physiological drift, because many ECG-ID pairs were recorded on the same day. We explicitly do **not** claim long-term drift from ECG-ID alone.
2. **`date_from_header`:** Parses the `ECG date` field from the `.hea` header comments (or `base_date`) and groups recordings taken on the same calendar date into the same session (`session_A`, `session_B`, ...). Subjects with recordings from only a single calendar date have no cross-session pair under this stricter rule.

---

## 2. Generalisation & Longer Time-Gap Dataset: PhysioNet PTB Diagnostic ECG (`ptbdb`)

- **Source:** PhysioNet ([PTB Diagnostic ECG Database](https://physionet.org/content/ptbdb/1.0.0/))
- **Subset Used:** Healthy control subjects (`Reason for admission: Healthy control` in `.hea` comments, cross-checked against the PhysioNet `CONTROLS` index) who have **multiple visits/recordings** (`patientXXX/s...`).
- **Sampling Rate & Channels:** 1000 Hz native, 15 leads (lead 0 corresponds to standard Einthoven lead `i`), resampled to 250 Hz.
- **Role in Study:** Provides an independent healthy-control generalisation cohort and true multi-visit separation where available in header dates, complementing ECG-ID.
- **Automated Download:** Run `make data` (or `python scripts/download_data.py --dataset all`). If PhysioNet bandwidth limits or offline environments block automated download, place the extracted `ptbdb/patientXXX/*` folders under `data/raw/ptb/`.

---

## 3. Optional Single-Session Baseline: MIT-BIH Normal Sinus Rhythm (`nsrdb`)

- **Adapter:** `MITDBNSRAdapter` in [adapters.py](file:///C:/Users/user1/Desktop/ECG-biometric-detection/ecgbio/data/adapters.py).
- **Use Case:** Extended continuous resting ECG recordings per subject (`128 Hz` native, resampled to `250 Hz`) for within-session temporal split verification.

---

## 4. Preprocessing, Quality Control, and Leakage Prevention

1. **Zero-phase Butterworth bandpass** (`0.5–40.0 Hz`, 4th-order SOS `sosfiltfilt`) after polyphase resampling to `250 Hz`.
2. **Per-recording normalisation** (`zscore` default, `robust` optional).
3. **R-peak detection** (`xqrs` default; `neurokit2` / `pantompkins` selectable) with failure logging.
4. **Beat Quality Control (QC):** Rejects flatlines, clipping, amplitude outliers (`|z| > 12.0`), RR outliers (`<300 ms` or `>2000 ms`), and beats with Pearson correlation `< 0.8` against the per-recording median beat over the core P–QRS–T window (`[0.125, 0.70]` of the beat window, avoiding false rejections from heart-rate variability in the post-T tail). Per-subject rejection rates are recorded in `DatasetPreparationSummary`.
5. **Split Hygiene:**
   - **Closed-set:** Contiguous temporal `[train | purge | val | purge | test]` with `purge_gap_beats = 2`.
   - **Cross-session:** Enrolment session split `[train | purge | val]`; probe session strictly isolated for final test only (`probe_used_for_tuning = False`).
   - **Open-set:** $K$-fold subject-disjoint splits (`70% known / 15% val-unknown / 15% test-unknown`); classifier trained exclusively on known subjects.
