# Multi-Seed Statistical Summary (Cluster Bootstrap 95% CIs & Holm-Corrected p-values)

| Dataset | Protocol | Model | Seeds (n) | Params | Rank-1 (%) Mean±SD | Rank-1 Subject 95% CI | Verif EER (%) Mean±SD | Multi-Day R1 (%) | Open-Set EER (%) | p_holm(R1 vs matched) | p_holm(EER vs matched) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ecgiddb | cross_session | cnn_lstm (N=5, softmax, pos=True) | 3 | 136568 | 73.42 ± 1.45 | [79.57, 89.73] (macro) | 6.22 ± 0.56 | 50.02 ± 0.72 | N/A | 0.0215 | 0.2157 |
| ecgiddb | cross_session | cnn_only (N=5, softmax, pos=True) | 3 | 103160 | 76.93 ± 4.35 | [80.94, 90.63] (macro) | 5.60 ± 0.41 | 60.46 ± 7.65 | N/A | 1.0000 | 0.5304 |
| ecgiddb | cross_session | cnn_param_matched (N=5, softmax, pos=True) | 3 | 138216 | 81.03 ± 1.04 | [82.94, 92.16] (macro) | 4.73 ± 0.13 | 67.74 ± 4.12 | N/A | N/A | N/A |
| ecgiddb | cross_session | cnn_transformer (N=5, softmax, pos=True) | 3 | 138873 | 76.20 ± 1.55 | [80.17, 89.97] (macro) | 5.72 ± 0.33 | 59.47 ± 5.64 | N/A | 0.4734 | 0.2157 |
| ecgiddb | cross_session | transformer_only (N=5, softmax, pos=True) | 3 | 46617 | 57.41 ± 7.72 | [63.62, 75.70] (macro) | 11.60 ± 3.14 | 40.19 ± 10.97 | N/A | 0.1935 | 0.4045 |
| ecgiddb | open_set | cnn_only (N=5, softmax, pos=True) | 3 | 101470 | 73.95 ± 5.79 | [77.53, 88.12] (macro) | 5.79 ± 1.07 | 57.99 ± 14.39 | 25.97 ± 4.46 | 1.0000 | 1.0000 |
| ecgiddb | open_set | cnn_param_matched (N=5, softmax, pos=True) | 3 | 136526 | 76.60 ± 9.51 | [78.40, 88.92] (macro) | 5.64 ± 1.86 | 64.09 ± 19.30 | 27.22 ± 7.66 | N/A | N/A |
| ecgiddb | open_set | cnn_transformer (N=5, softmax, pos=True) | 3 | 137183 | 76.60 ± 2.90 | [78.82, 89.47] (macro) | 6.33 ± 2.79 | 60.02 ± 7.57 | 28.57 ± 11.20 | 1.0000 | 1.0000 |
| ptbdb | cross_session | cnn_only (N=5, softmax, pos=True) | 3 | 98350 | 91.03 ± 2.20 | [80.40, 100.00] (macro) | 3.00 ± 0.75 | 84.39 ± 3.83 | N/A | 1.0000 | 1.0000 |
| ptbdb | cross_session | cnn_param_matched (N=5, softmax, pos=True) | 3 | 133406 | 92.16 ± 4.23 | [85.95, 99.94] (macro) | 2.96 ± 0.94 | 86.64 ± 6.89 | N/A | N/A | N/A |
| ptbdb | cross_session | cnn_transformer (N=5, softmax, pos=True) | 3 | 134063 | 90.93 ± 2.22 | [80.25, 99.84] (macro) | 2.50 ± 0.14 | 84.29 ± 3.91 | N/A | 1.0000 | 1.0000 |
