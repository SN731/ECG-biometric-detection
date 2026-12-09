# Temporal Drift Robustness (Real Session Gap vs Simulated Perturbations)

| Run | Dataset | Protocol | Model | Clean Rank-1 (%) | Clean EER (%) | Real:session_gap_1 R1% | Real:session_gap_2plus R1% | Real:same_day_recordings R1% | Real:multi_day_recordings R1% | Sim:awgn_snr_20dB R1% | Sim:awgn_snr_15dB R1% | Sim:awgn_snr_10dB R1% | Sim:baseline_wander R1% | Sim:hr_scale_0.9 R1% | Sim:hr_scale_1.1 R1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ecgiddb_cross_session_cnn_lstm_N5_softmax_pos1_s42 | ecgiddb | cross_session | cnn_lstm | 75.06 | 6.76 | 90.94 | 64.32 | 89.26 | 50.78 | 30.84 | 19.68 | 2.47 | 64.47 | 25.95 | 54.37 |
| ecgiddb_cross_session_cnn_lstm_N5_softmax_pos1_s43 | ecgiddb | cross_session | cnn_lstm | 72.93 | 6.27 | 89.53 | 61.70 | 86.71 | 49.34 | 33.74 | 22.12 | 5.92 | 64.30 | 28.00 | 63.37 |
| ecgiddb_cross_session_cnn_lstm_N5_softmax_pos1_s44 | ecgiddb | cross_session | cnn_lstm | 72.29 | 5.64 | 88.76 | 61.14 | 85.35 | 49.94 | 44.68 | 17.72 | 3.72 | 63.13 | 27.67 | 56.09 |
| ecgiddb_cross_session_cnn_only_N5_softmax_pos1_s42 | ecgiddb | cross_session | cnn_only | 80.43 | 5.46 | 90.83 | 73.39 | 87.23 | 68.79 | 41.49 | 17.79 | 2.93 | 71.82 | 32.91 | 66.01 |
| ecgiddb_cross_session_cnn_only_N5_softmax_pos1_s43 | ecgiddb | cross_session | cnn_only | 78.30 | 5.28 | 92.25 | 68.86 | 89.68 | 58.83 | 49.50 | 26.72 | 11.47 | 72.00 | 33.44 | 65.24 |
| ecgiddb_cross_session_cnn_only_N5_softmax_pos1_s44 | ecgiddb | cross_session | cnn_only | 72.07 | 6.07 | 86.47 | 62.32 | 82.77 | 53.76 | 42.62 | 20.89 | 7.35 | 65.79 | 29.83 | 55.38 |
| ecgiddb_cross_session_cnn_param_matched_N5_softmax_pos1_s42 | ecgiddb | cross_session | cnn_param_matched | 82.19 | 4.78 | 90.78 | 76.38 | 88.21 | 71.90 | 46.80 | 20.23 | 1.87 | 72.93 | 31.59 | 57.41 |
| ecgiddb_cross_session_cnn_param_matched_N5_softmax_pos1_s43 | ecgiddb | cross_session | cnn_param_matched | 80.21 | 4.82 | 90.78 | 73.06 | 87.55 | 67.66 | 56.20 | 25.45 | 2.14 | 71.12 | 33.44 | 65.71 |
| ecgiddb_cross_session_cnn_param_matched_N5_softmax_pos1_s44 | ecgiddb | cross_session | cnn_param_matched | 80.67 | 4.58 | 92.36 | 72.77 | 90.62 | 63.66 | 61.63 | 27.78 | 6.05 | 72.79 | 31.23 | 62.56 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s42 | ecgiddb | cross_session | cnn_transformer | 74.91 | 6.10 | 90.13 | 64.61 | 86.92 | 54.36 | 63.86 | 33.92 | 2.36 | 67.00 | 19.79 | 62.18 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s43 | ecgiddb | cross_session | cnn_transformer | 77.92 | 5.59 | 90.34 | 69.52 | 85.18 | 65.51 | 42.79 | 15.08 | 7.79 | 63.79 | 34.73 | 60.86 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s44 | ecgiddb | cross_session | cnn_transformer | 75.76 | 5.47 | 90.13 | 66.05 | 85.84 | 58.53 | 59.06 | 32.23 | 7.66 | 67.40 | 34.07 | 59.59 |
| ecgiddb_cross_session_transformer_only_N5_softmax_pos1_s42 | ecgiddb | cross_session | transformer_only | 65.42 | 9.19 | 83.09 | 53.47 | 74.71 | 49.52 | 62.69 | 52.32 | 20.52 | 50.78 | 4.49 | 6.23 |
| ecgiddb_cross_session_transformer_only_N5_softmax_pos1_s43 | ecgiddb | cross_session | transformer_only | 56.79 | 10.46 | 76.21 | 43.65 | 64.88 | 42.96 | 54.35 | 44.20 | 17.81 | 45.92 | 3.79 | 5.13 |
| ecgiddb_cross_session_transformer_only_N5_softmax_pos1_s44 | ecgiddb | cross_session | transformer_only | 50.01 | 15.14 | 75.94 | 32.47 | 62.82 | 28.10 | 48.21 | 40.06 | 12.04 | 36.12 | 5.41 | 4.27 |
| ecgiddb_open_set_cnn_only_N5_softmax_pos1_s42 | ecgiddb | open_set | cnn_only | 67.27 | 5.85 | 86.99 | 55.76 | 83.44 | 41.53 | 46.79 | 19.74 | 5.76 | 58.17 | 18.67 | 55.28 |
| ecgiddb_open_set_cnn_only_N5_softmax_pos1_s43 | ecgiddb | open_set | cnn_only | 77.22 | 4.69 | 82.92 | 73.19 | 81.73 | 68.19 | 43.84 | 17.92 | 3.49 | 66.42 | 43.29 | 60.72 |
| ecgiddb_open_set_cnn_only_N5_softmax_pos1_s44 | ecgiddb | open_set | cnn_only | 77.36 | 6.82 | 89.26 | 70.46 | 86.28 | 64.25 | 63.21 | 36.51 | 10.16 | 69.73 | 39.87 | 58.09 |
| ecgiddb_open_set_cnn_param_matched_N5_softmax_pos1_s42 | ecgiddb | open_set | cnn_param_matched | 67.77 | 7.46 | 86.31 | 56.94 | 82.50 | 44.32 | 50.21 | 25.17 | 3.89 | 67.44 | 25.70 | 42.21 |
| ecgiddb_open_set_cnn_param_matched_N5_softmax_pos1_s43 | ecgiddb | open_set | cnn_param_matched | 86.67 | 3.75 | 90.25 | 84.13 | 88.56 | 82.88 | 74.12 | 27.27 | 1.39 | 72.02 | 38.34 | 67.87 |
| ecgiddb_open_set_cnn_param_matched_N5_softmax_pos1_s44 | ecgiddb | open_set | cnn_param_matched | 75.35 | 5.71 | 85.53 | 69.44 | 82.33 | 65.08 | 61.78 | 32.90 | 11.44 | 71.52 | 21.88 | 51.45 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s42 | ecgiddb | open_set | cnn_transformer | 76.34 | 5.44 | 91.40 | 67.55 | 89.99 | 54.61 | 32.56 | 9.51 | 1.79 | 65.26 | 33.09 | 62.26 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s43 | ecgiddb | open_set | cnn_transformer | 79.62 | 4.11 | 87.68 | 73.91 | 85.07 | 68.68 | 52.31 | 10.42 | 2.49 | 59.46 | 37.50 | 56.97 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s44 | ecgiddb | open_set | cnn_transformer | 73.84 | 9.46 | 84.69 | 67.54 | 85.43 | 56.78 | 63.37 | 34.83 | 3.81 | 65.36 | 31.56 | 54.45 |
| ptbdb_cross_session_cnn_only_N5_softmax_pos1_s42 | ptbdb | cross_session | cnn_only | 92.71 | 2.48 | 97.95 | 87.46 | 100.00 | 87.32 | 85.82 | 35.76 | 26.45 | 86.55 | 39.90 | 92.93 |
| ptbdb_cross_session_cnn_only_N5_softmax_pos1_s43 | ptbdb | cross_session | cnn_only | 91.84 | 3.85 | 96.20 | 87.46 | 100.00 | 85.80 | 92.93 | 54.17 | 27.54 | 72.94 | 45.31 | 93.80 |
| ptbdb_cross_session_cnn_only_N5_softmax_pos1_s44 | ptbdb | cross_session | cnn_only | 88.54 | 2.66 | 89.62 | 87.46 | 100.00 | 80.06 | 87.39 | 80.71 | 50.18 | 80.14 | 27.87 | 89.42 |
| ptbdb_cross_session_cnn_param_matched_N5_softmax_pos1_s42 | ptbdb | cross_session | cnn_param_matched | 93.62 | 2.42 | 99.76 | 87.46 | 100.00 | 88.90 | 93.53 | 68.68 | 13.27 | 83.07 | 45.01 | 92.11 |
| ptbdb_cross_session_cnn_param_matched_N5_softmax_pos1_s43 | ptbdb | cross_session | cnn_param_matched | 95.47 | 2.42 | 98.01 | 92.91 | 100.00 | 92.11 | 96.74 | 60.25 | 29.47 | 88.45 | 50.70 | 95.59 |
| ptbdb_cross_session_cnn_param_matched_N5_softmax_pos1_s44 | ptbdb | cross_session | cnn_param_matched | 87.39 | 4.05 | 89.20 | 85.58 | 98.76 | 78.91 | 89.33 | 67.38 | 27.72 | 65.78 | 32.59 | 65.05 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s42 | ptbdb | cross_session | cnn_transformer | 89.33 | 2.42 | 91.19 | 87.46 | 100.00 | 81.43 | 93.65 | 57.35 | 7.86 | 82.41 | 38.63 | 92.59 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s43 | ptbdb | cross_session | cnn_transformer | 93.47 | 2.66 | 99.58 | 87.34 | 99.85 | 88.74 | 96.22 | 62.42 | 30.93 | 84.40 | 57.71 | 96.40 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s44 | ptbdb | cross_session | cnn_transformer | 89.99 | 2.42 | 92.64 | 87.34 | 99.85 | 82.69 | 89.90 | 83.07 | 25.27 | 81.83 | 57.01 | 90.11 |
