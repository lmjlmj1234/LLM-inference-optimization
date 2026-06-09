## FP16 vs FP32 Comparison

| batch | seq_len | fp16 tokens/s | fp32 tokens/s | faster | fp16 peak_alloc_MB | fp32 peak_alloc_MB | memory winner |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| 1 | 32  | 866.11 | 893.51 | FP32 | 49.1 | 89.1 | FP16 |
| 1 | 64  | 608.18 | 816.41 | FP32 | 53.0 | 96.9 | FP16 |
| 1 | 128 | 688.63 | 625.19 | FP16 | 60.9 | 112.6 | FP16 |
| 1 | 256 | 560.16 | 620.22 | FP32 | 76.6 | 144.0 | FP16 |
| 2 | 32  | 1124.24 | 1211.50 | FP32 | 53.8 | 98.5 | FP16 |
| 2 | 64  | 1156.32 | 1272.57 | FP32 | 61.7 | 115.8 | FP16 |
| 2 | 128 | 1082.27 | 1069.78 | FP16 | 77.4 | 145.6 | FP16 |
| 2 | 256 | 1058.76 | 772.20 | FP16 | 108.8 | 208.4 | FP16 |

### Summary
- **Memory:** FP16 wins in every tested configuration.
- **Throughput:** Mixed results; no universal winner in this tiny baseline.
- **Practical conclusion:** FP16 is the preferred baseline for future experiments because it provides substantial memory savings and competitive performance.
