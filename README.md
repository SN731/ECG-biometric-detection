# ECG Biometric Recognition Using CNN–Transformer Models

[![CI](https://github.com/SN731/ECG-biometric-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/SN731/ECG-biometric-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/downloads/release/python-3119/)

> **Live Demo:** _Deployment link will be added upon completion of Phase 7._
>
> **Research Disclaimer:** This project is an academic research prototype for ECG biometric evaluation. It is **not** a medical device and must **not** be used for clinical diagnosis or real-world physical/digital security access control.

---

## Abstract-Style Overview

Electrocardiogram (ECG) signals provide an intrinsic, hard-to-spoof biometric modality, yet practical deployment is challenged by inter-session physiological variability and unknown-subject (open-set) impostors. This repository provides a strictly controlled, reproducible benchmark comparing a **CNN-only** baseline, a **parameter-matched CNN**, and a **Hybrid CNN–Transformer** model sharing an identical preprocessing pipeline, 1D convolutional stem, dataset splits, losses, and random seeds across four evaluation protocols:

1. **Closed-Set Identification (Protocol A)** — temporal contiguous within-session splits with purge gaps to prevent beat-level leakage.
2. **Cross-Session Identification (Protocol B)** — enrolment on Session A, testing on Session B (and B→A), with threshold/early-stopping tuning strictly confined to the enrolment session.
3. **Verification (Protocol C)** — genuine vs. impostor cosine distance evaluation with single-beat and multi-beat ($k$-beat) score fusion.
4. **Open-Set Recognition (Protocol D)** — $K$-fold subject-disjoint evaluation (70% known / 15% val-unknown / 15% test-unknown) with unknown-user rejection thresholds calibrated on validation data only.

---

## System & Model Architecture

```mermaid
flowchart LR
    A[Raw ECG Signal] --> B[0.5-40 Hz Bandpass & Resample 250 Hz]
    B --> C[Z-score / Robust Norm & R-Peak Detection]
    C --> D[Beat Segmentation & QC Filtering]
    D --> E[Shared 1D Conv Stem]
    E -->|CNN-Only / Param-Matched| F1[Global Pool -> Linear -> L2 Embed 128d]
    E -->|Hybrid| F2[PosEnc + Transformer Encoder -> Attn Pool -> L2 Embed 128d]
    F1 --> G[Cosine Matching / Classifier Head]
    F2 --> G
    G --> H[ONNX Runtime + FastAPI + React Demo]
```

---

## Quickstart (3 Commands)

```bash
git clone https://github.com/SN731/ECG-biometric-detection.git && cd ECG-biometric-detection
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
make reproduce-fast
```

_(On Windows PowerShell, activate via `.venv\Scripts\Activate.ps1`.)_

---

## Reproduction Instructions

1. Download and inspect datasets: `make data`
2. Run the full multi-seed experiment suite (or `make reproduce-fast` for CPU smoke verification): `make reproduce`
3. Generated CSV/LaTeX tables and 300 dpi PNG + vector PDF/SVG figures are written to `experiments/results/tables/` and `experiments/results/figures/`.
4. See [docs/REPRODUCE.md](docs/REPRODUCE.md) (added in Phase 4) for exact hardware, seed, and Colab GPU instructions.

---

## Headline Results Summary

_Populated strictly from verified experiment runs in Phase 3–4 (no placeholder or fabricated numbers)._

| Model | Params | Closed-Set Top-1 (%) | Cross-Session Top-1 (%) | Verification EER (%) | Open-Set F1 / AUROC | CPU Latency (ms/beat) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CNN-Only | TBD | TBD | TBD | TBD | TBD | TBD |
| CNN (Param-Matched) | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid CNN–Transformer | TBD | TBD | TBD | TBD | TBD | TBD |

---

## Repository Structure

```text
├── configs/             # Base, model, protocol, fast, and ablation YAML configs
├── ecgbio/              # Core Python package (data, models, training, eval, export, viz)
├── scripts/             # CLI runners for data, experiments, tables, figures, ONNX export
├── experiments/         # Deterministic split JSONs & committed run results/tables/figures
├── notebooks/           # Legacy prototype, EDA, results explorer, Colab quickstart
├── backend/             # FastAPI + SQLAlchemy (encrypted templates) + ONNX Runtime (Phase 5)
├── frontend/            # React + Vite + TypeScript + Tailwind live demo & dashboard (Phase 6)
├── docker/              # Multi-stage Dockerfiles & compose stack (Phase 7)
├── docs/                # Architecture, dataset/model cards, API, privacy, deployment guides
└── tests/               # Unit, leakage, parity, and API test suite
```

---

## Limitations

- Public benchmarks such as ECG-ID have a modest subject cohort (90 subjects) and often short intervals between recordings (same day or short gaps); cross-session results must not be overclaimed as multi-year physiological drift.
- Single-lead resting ECG recordings do not capture arrhythmia, exercise motion artifacts, or clinical variability.
- Biometric templates are sensitive personal data; all stored demo templates are encrypted at rest and never retained as raw medical waveforms by default.

---

## Ethics & Privacy

This software processes physiological waveforms solely for academic biometric research. The demo backend stores encrypted mathematical embeddings rather than raw ECG waveforms by default and supports immediate user template deletion. See [docs/PRIVACY.md](docs/PRIVACY.md) (added in Phase 5).

---

## Citation

```bibtex
@software{sn731_ecg_biometric_2026,
  author = {SN731},
  title  = {ECG Biometric Recognition Using CNN-Transformer Models: A Cross-Session and Open-Set Evaluation Study},
  year   = {2026},
  url    = {https://github.com/SN731/ECG-biometric-detection}
}
```
