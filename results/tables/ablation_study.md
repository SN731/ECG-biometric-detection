# CNN-Transformer Ablation Study

| Run | Dataset | Protocol | Seed | SeqLen (N) | PosEnc | Head | Params | Rank-1 (%) | Verif EER (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s42 | ecgiddb | cross_session | 42 | 5 | True | softmax | 138873 | 74.91 | 6.10 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s43 | ecgiddb | cross_session | 43 | 5 | True | softmax | 138873 | 77.92 | 5.59 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s44 | ecgiddb | cross_session | 44 | 5 | True | softmax | 138873 | 75.76 | 5.47 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s45 | ecgiddb | cross_session | 45 | 5 | True | softmax | 138873 | 72.24 | 5.35 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s46 | ecgiddb | cross_session | 46 | 5 | True | softmax | 138873 | 75.87 | 6.49 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s42_k0 | ecgiddb | open_set | 42 | 5 | True | softmax | 136533 | 73.19 | 6.36 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s42_k1 | ecgiddb | open_set | 42 | 5 | True | softmax | 136533 | 77.60 | 6.08 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s42_k2 | ecgiddb | open_set | 42 | 5 | True | softmax | 136598 | 82.71 | 4.30 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s42_k3 | ecgiddb | open_set | 42 | 5 | True | softmax | 136663 | 72.54 | 6.53 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s42_k4 | ecgiddb | open_set | 42 | 5 | True | softmax | 136598 | 85.92 | 3.67 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s43_k0 | ecgiddb | open_set | 43 | 5 | True | softmax | 136533 | 76.68 | 8.69 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s43_k1 | ecgiddb | open_set | 43 | 5 | True | softmax | 136533 | 77.43 | 5.30 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s43_k2 | ecgiddb | open_set | 43 | 5 | True | softmax | 136598 | 86.38 | 6.04 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s43_k3 | ecgiddb | open_set | 43 | 5 | True | softmax | 136663 | 66.41 | 9.35 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s43_k4 | ecgiddb | open_set | 43 | 5 | True | softmax | 136598 | 70.90 | 7.33 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s44_k0 | ecgiddb | open_set | 44 | 5 | True | softmax | 136533 | 73.07 | 6.91 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s44_k1 | ecgiddb | open_set | 44 | 5 | True | softmax | 136533 | 76.16 | 5.74 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s44_k2 | ecgiddb | open_set | 44 | 5 | True | softmax | 136598 | 85.67 | 5.57 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s44_k3 | ecgiddb | open_set | 44 | 5 | True | softmax | 136663 | 69.52 | 9.43 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s44_k4 | ecgiddb | open_set | 44 | 5 | True | softmax | 136598 | 82.35 | 4.53 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s42 | ptbdb | cross_session | 42 | 5 | True | softmax | 134063 | 89.33 | 2.42 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s43 | ptbdb | cross_session | 43 | 5 | True | softmax | 134063 | 93.47 | 2.66 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s44 | ptbdb | cross_session | 44 | 5 | True | softmax | 134063 | 89.99 | 2.42 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s45 | ptbdb | cross_session | 45 | 5 | True | softmax | 134063 | 87.36 | 3.02 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s46 | ptbdb | cross_session | 46 | 5 | True | softmax | 134063 | 89.51 | 2.48 |
