# CNN-Transformer Ablation Study

| Run | SeqLen (N) | PosEnc | Head | CNN Depth | Layers | Heads | Params | Rank-1 (%) | Verif EER (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_transformer_N5_arcface_pos1_cnn3_L2_H4 | 5 | True | arcface | 3 | 2 | 4 | 122849 | 81.84 | 4.63 |
| cnn_transformer_N5_softmax_pos0_cnn3_L2_H4 | 5 | False | softmax | 3 | 2 | 4 | 122937 | 84.81 | 4.12 |
| cnn_transformer_N5_softmax_pos1_cnn3_L2_H4 | 5 | True | softmax | 3 | 2 | 4 | 122937 | 86.46 | 4.54 |
