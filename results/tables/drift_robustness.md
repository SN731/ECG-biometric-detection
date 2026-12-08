# Temporal Drift Robustness (Real Session Gap vs Simulated Perturbations)

| Run | Model | Clean Rank-1 (%) | Clean EER (%) | Real:session_gap_1 R1% | Real:session_gap_2plus R1% | Real:same_day_recordings R1% | Real:multi_day_recordings R1% | Sim:awgn_snr_20dB R1% | Sim:awgn_snr_15dB R1% | Sim:awgn_snr_10dB R1% | Sim:baseline_wander R1% | Sim:hr_scale_0.9 R1% | Sim:hr_scale_1.1 R1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_lstm_N5_softmax_pos1_cnn3_L2_H4 | cnn_lstm | 81.78 | 4.34 | 87.02 | 86.72 | 86.99 | 86.58 | 25.26 | 10.79 | 3.08 | 76.22 | 27.46 | 67.53 |
| cnn_only_N5_softmax_pos1_cnn3_L2_H4 | cnn_only | 84.59 | 4.51 | 91.00 | 84.69 | 91.11 | 80.61 | 23.23 | 11.17 | 1.82 | 80.96 | 35.17 | 70.12 |
| cnn_transformer_N5_arcface_pos1_cnn3_L2_H4 | cnn_transformer | 81.84 | 4.63 | 89.20 | 87.23 | 88.70 | 86.87 | 40.84 | 16.02 | 1.38 | 73.80 | 25.76 | 64.01 |
| cnn_transformer_N5_softmax_pos0_cnn3_L2_H4 | cnn_transformer | 84.81 | 4.12 | 93.07 | 86.09 | 91.35 | 84.73 | 22.95 | 14.58 | 1.71 | 78.43 | 33.08 | 73.31 |
| cnn_transformer_N5_softmax_pos1_cnn3_L2_H4 | cnn_transformer | 86.46 | 4.54 | 93.13 | 87.82 | 91.56 | 87.23 | 27.35 | 8.92 | 1.82 | 79.75 | 32.36 | 69.79 |
| transformer_only_N5_softmax_pos1_cnn3_L2_H4 | transformer_only | 83.98 | 4.36 | 90.34 | 86.01 | 87.02 | 89.02 | 83.49 | 76.28 | 32.47 | 79.47 | 14.58 | 15.30 |
