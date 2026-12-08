# Baseline & Proposed Model Comparison

| Run | Model | Params | Size (MB) | Epoch (s) | Latency (ms/seq) | Rank-1 (%) | Rank-5 (%) | Verif EER (%) | AUROC | Open-Set EER (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_lstm_N5_softmax_pos1_cnn3_L2_H4 | cnn_lstm | 120440 | 1.42 | 16.96 | 4.42 | 81.78 | 94.33 | 4.34 | 0.9850 | 3.92 |
| cnn_only_N5_softmax_pos1_cnn3_L2_H4 | cnn_only | 53752 | 0.65 | 15.63 | 3.20 | 84.59 | 95.43 | 4.51 | 0.9870 | 4.12 |
| cnn_transformer_N5_arcface_pos1_cnn3_L2_H4 | cnn_transformer | 122849 | 1.47 | 18.96 | 5.81 | 81.84 | 94.99 | 4.63 | 0.9835 | 4.27 |
| cnn_transformer_N5_softmax_pos0_cnn3_L2_H4 | cnn_transformer | 122937 | 1.47 | 18.08 | 6.86 | 84.81 | 95.05 | 4.12 | 0.9837 | 3.56 |
| cnn_transformer_N5_softmax_pos1_cnn3_L2_H4 | cnn_transformer | 122937 | 1.47 | 17.21 | 5.28 | 86.46 | 94.44 | 4.54 | 0.9843 | 4.26 |
| transformer_only_N5_softmax_pos1_cnn3_L2_H4 | transformer_only | 80089 | 0.96 | 11.70 | 3.06 | 83.98 | 92.90 | 4.36 | 0.9839 | 3.12 |
