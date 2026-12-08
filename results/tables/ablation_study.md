# CNN-Transformer Ablation Study

| Run | SeqLen (N) | PosEnc | Head | CNN Depth | Layers | Heads | Params | Rank-1 (%) | Verif EER (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_transformer_N5_softmax_pos0_cnn3_L2_H4_sub12 | 5 | False | softmax | 3 | 2 | 4 | 117997 | 75.11 | 7.02 |
| cnn_transformer_N5_softmax_pos1_cnn3_L2_H4_sub12 | 5 | True | softmax | 3 | 2 | 4 | 117997 | 76.82 | 7.26 |
