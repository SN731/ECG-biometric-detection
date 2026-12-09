# Multi-Seed Statistical Summary (Mean ± SD, 95% CI, Paired t-test)

| Dataset | Protocol | Model | Seeds (n) | Params | Rank-1 (%) Mean±SD | Verif EER (%) Mean±SD | Multi-Day R1 (%) | Open-Set EER (%) | p vs cnn_only | p vs param_matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ecgiddb | cross_session | cnn_lstm (softmax, pos=True) | 3 | 136568 | 73.42 ± 1.45 (95% CI ±3.61) | 6.22 ± 0.56 (95% CI ±1.40) | 50.02 ± 0.72 (95% CI ±1.79) | N/A | 0.2006 | 0.0027 |
| ecgiddb | cross_session | cnn_only (softmax, pos=True) | 3 | 103160 | 76.93 ± 4.35 (95% CI ±10.80) | 5.60 ± 0.41 (95% CI ±1.02) | 60.46 ± 7.65 (95% CI ±19.00) | N/A | N/A | 0.2113 |
| ecgiddb | cross_session | cnn_param_matched (softmax, pos=True) | 3 | 138216 | 81.03 ± 1.04 (95% CI ±2.57) | 4.73 ± 0.13 (95% CI ±0.32) | 67.74 ± 4.12 (95% CI ±10.23) | N/A | 0.2113 | N/A |
| ecgiddb | cross_session | cnn_transformer (softmax, pos=True) | 3 | 138873 | 76.20 ± 1.55 (95% CI ±3.86) | 5.72 ± 0.33 (95% CI ±0.82) | 59.47 ± 5.64 (95% CI ±14.00) | N/A | 0.8091 | 0.0789 |
| ecgiddb | cross_session | transformer_only (softmax, pos=True) | 3 | 46617 | 57.41 ± 7.72 (95% CI ±19.18) | 11.60 ± 3.14 (95% CI ±7.79) | 40.19 ± 10.97 (95% CI ±27.26) | N/A | 0.0132 | 0.0276 |
| ecgiddb | open_set | cnn_only (softmax, pos=True) | 3 | 101470 | 73.95 ± 5.79 (95% CI ±14.37) | 5.79 ± 1.07 (95% CI ±2.65) | 57.99 ± 14.39 (95% CI ±35.75) | 25.97 ± 4.46 (95% CI ±11.07) | N/A | 0.5267 |
| ecgiddb | open_set | cnn_param_matched (softmax, pos=True) | 3 | 136526 | 76.60 ± 9.51 (95% CI ±23.63) | 5.64 ± 1.86 (95% CI ±4.61) | 64.09 ± 19.30 (95% CI ±47.94) | 27.22 ± 7.66 (95% CI ±19.03) | 0.5267 | N/A |
| ecgiddb | open_set | cnn_transformer (softmax, pos=True) | 3 | 137183 | 76.60 ± 2.90 (95% CI ±7.20) | 6.33 ± 2.79 (95% CI ±6.92) | 60.02 ± 7.57 (95% CI ±18.81) | 28.57 ± 11.20 (95% CI ±27.83) | 0.5426 | 0.9994 |
| ptbdb | cross_session | cnn_only (softmax, pos=True) | 3 | 98350 | 91.03 ± 2.20 (95% CI ±5.46) | 3.00 ± 0.75 (95% CI ±1.85) | 84.39 ± 3.83 (95% CI ±9.51) | N/A | N/A | 0.5003 |
| ptbdb | cross_session | cnn_param_matched (softmax, pos=True) | 3 | 133406 | 92.16 ± 4.23 (95% CI ±10.51) | 2.96 ± 0.94 (95% CI ±2.34) | 86.64 ± 6.89 (95% CI ±17.11) | N/A | 0.5003 | N/A |
| ptbdb | cross_session | cnn_transformer (softmax, pos=True) | 3 | 134063 | 90.93 ± 2.22 (95% CI ±5.52) | 2.50 ± 0.14 (95% CI ±0.35) | 84.29 ± 3.91 (95% CI ±9.71) | N/A | 0.9567 | 0.6057 |
