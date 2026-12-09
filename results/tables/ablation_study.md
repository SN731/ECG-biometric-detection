# CNN-Transformer Ablation Study

| Run | Dataset | Protocol | Seed | SeqLen (N) | PosEnc | Head | Params | Rank-1 (%) | Verif EER (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s42 | ecgiddb | cross_session | 42 | 5 | True | softmax | 138873 | 74.91 | 6.10 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s43 | ecgiddb | cross_session | 43 | 5 | True | softmax | 138873 | 77.92 | 5.59 |
| ecgiddb_cross_session_cnn_transformer_N5_softmax_pos1_s44 | ecgiddb | cross_session | 44 | 5 | True | softmax | 138873 | 75.76 | 5.47 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s42 | ecgiddb | open_set | 42 | 5 | True | softmax | 137183 | 76.34 | 5.44 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s43 | ecgiddb | open_set | 43 | 5 | True | softmax | 137183 | 79.62 | 4.11 |
| ecgiddb_open_set_cnn_transformer_N5_softmax_pos1_s44 | ecgiddb | open_set | 44 | 5 | True | softmax | 137183 | 73.84 | 9.46 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s42 | ptbdb | cross_session | 42 | 5 | True | softmax | 134063 | 89.33 | 2.42 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s43 | ptbdb | cross_session | 43 | 5 | True | softmax | 134063 | 93.47 | 2.66 |
| ptbdb_cross_session_cnn_transformer_N5_softmax_pos1_s44 | ptbdb | cross_session | 44 | 5 | True | softmax | 134063 | 89.99 | 2.42 |
