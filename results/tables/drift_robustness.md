# Temporal Drift Robustness (Real Session Gap vs Simulated Perturbations)

| Run | Model | Clean Rank-1 (%) | Clean EER (%) | Real:session_gap_1 R1% | Real:session_gap_2plus R1% | Real:same_day_recordings R1% | Real:multi_day_recordings R1% | Sim:awgn_snr_20dB R1% | Sim:awgn_snr_10dB R1% | Sim:baseline_wander R1% | Sim:hr_scale_0.9 R1% | Sim:hr_scale_1.1 R1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_lstm_N5_softmax_pos1_cnn3_L2_H4_sub12 | cnn_lstm | 76.39 | 6.53 | 96.71 | 83.15 | 98.04 | 79.78 | 46.35 | 15.88 | 71.67 | 42.06 | 74.68 |
| cnn_only_N5_softmax_pos1_cnn3_L2_H4_sub12 | cnn_only | 68.24 | 7.10 | 90.53 | 85.36 | 82.89 | 88.09 | 78.54 | 8.58 | 64.38 | 36.91 | 70.82 |
| cnn_transformer_N5_softmax_pos0_cnn3_L2_H4_sub12 | cnn_transformer | 75.11 | 7.02 | 95.88 | 83.65 | 97.56 | 80.39 | 72.53 | 8.58 | 75.54 | 46.35 | 74.68 |
| cnn_transformer_N5_softmax_pos1_cnn3_L2_H4_sub12 | cnn_transformer | 76.82 | 7.26 | 98.77 | 76.23 | 99.27 | 71.48 | 76.82 | 8.58 | 72.96 | 39.48 | 74.25 |
| transformer_only_N5_softmax_pos1_cnn3_L2_H4_sub12 | transformer_only | 41.63 | 30.65 | 43.62 | 28.89 | 37.65 | 28.88 | 36.91 | 23.18 | 37.77 | 26.18 | 36.05 |
