# Multi-Seed Statistical Summary (Cluster Bootstrap 95% CIs & Holm-Corrected p-values)

| Dataset | Protocol | Model | Seeds (n) | Params | Rank-1 (%) Mean±SD | Rank-1 Subject 95% CI | Verif EER (%) Mean±SD | Multi-Day R1 (%) | Open-Set EER (%) | Comparison Scope | R1 vs matched p | EER vs matched p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ecgiddb | cross_session | cnn_lstm (N=5, softmax, pos=True) | 5 | 136568 | 73.20 ± 1.09 | [59.48, 85.90] | 6.72 ± 0.93 | 49.96 ± 0.95 | N/A | Exploratory | Exploratory p=0.0007 | Exploratory p=0.0034 |
| ecgiddb | cross_session | cnn_only (N=5, softmax, pos=True) | 5 | 103160 | 77.58 ± 3.62 | [67.81, 88.88] | 5.41 ± 0.49 | 61.06 ± 7.03 | N/A | Exploratory | Exploratory p=0.1215 | Exploratory p=0.1403 |
| ecgiddb | cross_session | cnn_param_matched (N=5, softmax, pos=True) | 5 | 138216 | 80.43 ± 2.10 | [68.75, 90.17] | 4.83 ± 0.76 | 66.21 ± 5.94 | N/A | Reference | N/A | N/A |
| ecgiddb | cross_session | cnn_transformer (N=5, softmax, pos=True) | 5 | 138873 | 75.34 ± 2.06 | [59.90, 87.34] | 5.80 ± 0.48 | 57.70 ± 4.68 | N/A | Primary (Holm m=2) | p_holm=0.0332 | p_holm=0.0105 |
| ecgiddb | cross_session | transformer_only (N=5, softmax, pos=True) | 5 | 46617 | 56.29 ± 5.69 | [45.67, 66.18] | 11.28 ± 2.34 | 37.17 ± 8.91 | N/A | Exploratory | Exploratory p=0.0005 | Exploratory p=0.0062 |
| ecgiddb | open_set | cnn_only (N=5, softmax, pos=True) | 15 | 100820 | 78.94 ± 5.01 | [70.36, 87.25] | 6.03 ± 1.20 | 65.60 ± 11.62 | 27.05 ± 4.22 | Exploratory | Exploratory p=0.7546 | Exploratory p=0.9004 |
| ecgiddb | open_set | cnn_param_matched (N=5, softmax, pos=True) | 15 | 135876 | 80.41 ± 4.22 | [70.61, 88.75] | 5.28 ± 0.74 | 67.39 ± 11.39 | 25.76 ± 4.35 | Reference | N/A | N/A |
| ecgiddb | open_set | cnn_transformer (N=5, softmax, pos=True) | 15 | 136533 | 77.10 ± 6.33 | [66.55, 85.52] | 6.39 ± 1.74 | 63.88 ± 14.18 | 26.61 ± 5.71 | Exploratory | Exploratory p=0.7879 | Exploratory p=0.7133 |
| ptbdb | cross_session | cnn_only (N=5, softmax, pos=True) | 5 | 98350 | 90.02 ± 3.14 | [73.18, 99.92] | 3.13 ± 0.58 | 82.70 ± 5.37 | N/A | Exploratory | Exploratory p=0.2614 | Exploratory p=0.3920 |
| ptbdb | cross_session | cnn_param_matched (N=5, softmax, pos=True) | 5 | 133406 | 91.92 ± 3.02 | [79.74, 99.64] | 3.77 ± 1.51 | 86.14 ± 4.92 | N/A | Reference | N/A | N/A |
| ptbdb | cross_session | cnn_transformer (N=5, softmax, pos=True) | 5 | 134063 | 89.93 ± 2.22 | [72.56, 99.94] | 2.60 ± 0.26 | 82.58 ± 3.84 | N/A | Exploratory | Exploratory p=0.1815 | Exploratory p=0.1646 |
