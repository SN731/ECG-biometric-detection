# Multi-Seed Statistical Summary (Cluster Bootstrap 95% CIs & Holm-Corrected p-values)

| Dataset | Protocol | Model | Seeds (n) | Params | Rank-1 (%) Mean±SD | Rank-1 Subject 95% CI | Verif EER (%) Mean±SD | Multi-Day R1 (%) | Open-Set EER (%) | Comparison Scope | R1 vs matched p | EER vs matched p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ecgiddb | cross_session | cnn_lstm (N=5, softmax, pos=True) | 5 | 136568 | 73.20 ± 1.09 | [59.48, 85.90] | 6.72 ± 0.93 | 49.96 ± 0.95 | N/A | Exploratory | Exploratory p=0.0007 | Exploratory p=0.0034 |
| ecgiddb | cross_session | cnn_only (N=5, softmax, pos=True) | 5 | 103160 | 77.58 ± 3.62 | [67.81, 88.88] | 5.41 ± 0.49 | 61.06 ± 7.03 | N/A | Exploratory | Exploratory p=0.1215 | Exploratory p=0.1403 |
| ecgiddb | cross_session | cnn_param_matched (N=5, softmax, pos=True) | 5 | 138216 | 80.43 ± 2.10 | [68.75, 90.17] | 4.83 ± 0.76 | 66.21 ± 5.94 | N/A | Reference | N/A | N/A |
| ecgiddb | cross_session | cnn_transformer (N=5, softmax, pos=True) | 5 | 138873 | 75.34 ± 2.06 | [59.90, 87.34] | 5.80 ± 0.48 | 57.70 ± 4.68 | N/A | Primary (Holm m=2) | p_holm=0.0332 | p_holm=0.0105 |
| ecgiddb | cross_session | transformer_only (N=5, softmax, pos=True) | 5 | 46617 | 56.29 ± 5.69 | [45.67, 66.18] | 11.28 ± 2.34 | 37.17 ± 8.91 | N/A | Exploratory | Exploratory p=0.0005 | Exploratory p=0.0062 |
| ecgiddb | open_set | cnn_only (N=5, softmax, pos=True) | 12 | 100820 | 78.80 ± 5.08 | [71.12, 87.22] | 6.35 ± 1.11 | 66.02 ± 12.04 | 27.38 ± 4.37 | Exploratory | Exploratory p=0.4647 | Exploratory p=0.0075 |
| ecgiddb | open_set | cnn_param_matched (N=5, softmax, pos=True) | 12 | 135876 | 80.19 ± 4.50 | [71.34, 88.29] | 5.40 ± 0.75 | 67.72 ± 12.60 | 25.02 ± 4.50 | Reference | N/A | N/A |
| ecgiddb | open_set | cnn_transformer (N=5, softmax, pos=True) | 12 | 136533 | 76.45 ± 6.12 | [66.28, 85.16] | 6.69 ± 1.63 | 64.31 ± 14.76 | 26.32 ± 6.27 | Exploratory | Exploratory p=0.2501 | Exploratory p=0.1730 |
| ptbdb | cross_session | cnn_only (N=5, softmax, pos=True) | 5 | 98350 | 90.02 ± 3.14 | [73.18, 99.92] | 3.13 ± 0.58 | 82.70 ± 5.37 | N/A | Exploratory | Exploratory p=0.2614 | Exploratory p=0.3920 |
| ptbdb | cross_session | cnn_param_matched (N=5, softmax, pos=True) | 5 | 133406 | 91.92 ± 3.02 | [79.74, 99.64] | 3.77 ± 1.51 | 86.14 ± 4.92 | N/A | Reference | N/A | N/A |
| ptbdb | cross_session | cnn_transformer (N=5, softmax, pos=True) | 5 | 134063 | 89.93 ± 2.22 | [72.56, 99.94] | 2.60 ± 0.26 | 82.58 ± 3.84 | N/A | Exploratory | Exploratory p=0.1815 | Exploratory p=0.1646 |
