# Baseline & Proposed Model Comparison

| Run | Model | Params | Size (MB) | Epoch (s) | Latency (ms/seq) | Rank-1 (%) | Rank-5 (%) | Verif EER (%) | AUROC | Open-Set EER (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_lstm_N5_softmax_pos1_cnn3_L2_H4_sub12 | cnn_lstm | 115500 | 1.36 | 3.26 | 2.45 | 76.39 | 91.42 | 6.53 | 0.9545 | 10.44 |
| cnn_only_N5_softmax_pos1_cnn3_L2_H4_sub12 | cnn_only | 48812 | 0.59 | 3.35 | 1.80 | 68.24 | 99.14 | 7.10 | 0.9693 | 8.32 |
| cnn_transformer_N5_softmax_pos0_cnn3_L2_H4_sub12 | cnn_transformer | 117997 | 1.41 | 3.44 | 2.52 | 75.11 | 100.00 | 7.02 | 0.9708 | 8.77 |
| cnn_transformer_N5_softmax_pos1_cnn3_L2_H4_sub12 | cnn_transformer | 117997 | 1.41 | 3.64 | 3.68 | 76.82 | 100.00 | 7.26 | 0.9721 | 9.52 |
| transformer_only_N5_softmax_pos1_cnn3_L2_H4_sub12 | transformer_only | 75149 | 0.90 | 2.25 | 1.08 | 41.63 | 90.99 | 30.65 | 0.8109 | 42.21 |
