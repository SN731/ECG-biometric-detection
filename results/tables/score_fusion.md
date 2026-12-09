# Multi-Sequence Score Fusion EER (k = 1, 3, 5, 10)

| Dataset | Protocol | Model | Runs | k=1 EER (%) | k=3 EER (%) | k=5 EER (%) | k=10 EER (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecgiddb | cross_session | cnn_lstm (N=5) | 2 | 7.47 ± 0.97 | 7.37 ± 1.02 | 7.21 ± 0.94 | 6.93 ± 0.99 |
| ecgiddb | cross_session | cnn_only (N=5) | 2 | 5.12 ± 0.60 | 5.01 ± 0.54 | 4.97 ± 0.48 | 4.76 ± 0.49 |
| ecgiddb | cross_session | cnn_param_matched (N=5) | 2 | 4.99 ± 1.48 | 4.88 ± 1.51 | 4.75 ± 1.52 | 4.59 ± 1.56 |
| ecgiddb | cross_session | cnn_transformer (N=5) | 2 | 5.92 ± 0.81 | 5.80 ± 0.80 | 5.75 ± 0.96 | 5.49 ± 1.17 |
| ecgiddb | cross_session | transformer_only (N=5) | 2 | 10.79 ± 1.20 | 10.47 ± 1.31 | 10.10 ± 1.31 | 9.47 ± 1.29 |
| ecgiddb | open_set | cnn_only (N=5) | 12 | 6.35 ± 1.11 | 6.31 ± 1.11 | 6.22 ± 1.14 | 6.02 ± 1.27 |
| ecgiddb | open_set | cnn_param_matched (N=5) | 12 | 5.40 ± 0.75 | 5.34 ± 0.74 | 5.24 ± 0.72 | 4.93 ± 0.78 |
| ecgiddb | open_set | cnn_transformer (N=5) | 12 | 6.69 ± 1.63 | 6.62 ± 1.72 | 6.53 ± 1.76 | 6.25 ± 1.80 |
| ptbdb | cross_session | cnn_only (N=5) | 2 | 3.34 ± 0.32 | 3.24 ± 0.32 | 3.17 ± 0.28 | 3.04 ± 0.23 |
| ptbdb | cross_session | cnn_param_matched (N=5) | 2 | 4.99 ± 1.54 | 5.00 ± 1.63 | 4.97 ± 1.69 | 4.97 ± 1.71 |
| ptbdb | cross_session | cnn_transformer (N=5) | 2 | 2.75 ± 0.38 | 2.69 ± 0.41 | 2.63 ± 0.35 | 2.50 ± 0.25 |
