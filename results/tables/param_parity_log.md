# Parameter Parity Check Log (±5% Tolerance)

Reference model: cnn_transformer (138,873 trainable params, 88 classes, configs/default.yaml).

| Model | Trainable Params | Delta vs Reference | Within ±5% |
| --- | :---: | :---: | :---: |
| cnn_param_matched | 138,216 | -0.47% | True |
| cnn_lstm | 136,568 | -1.66% | True |
| cnn_transformer | 138,873 | +0.00% | True |

All three matched architectures within ±5%: **True**
