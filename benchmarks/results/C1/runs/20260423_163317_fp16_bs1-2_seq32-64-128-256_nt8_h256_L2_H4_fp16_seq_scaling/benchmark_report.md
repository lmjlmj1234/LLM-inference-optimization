# C1 Offline Tiny Transformer CUDA Baseline Report
- Time: 2026-04-23 16:33:18.890885

- Model: randomly initialized decoder-only tiny transformer
- Backend: PyTorch CUDA
- Note: This benchmark does not require internet or Hugging Face model download.


## Run Metadata
- Run ID: `20260423_163317_fp16_bs1-2_seq32-64-128-256_nt8_h256_L2_H4_fp16_seq_scaling`

- Run name: `fp16_seq_scaling`

- Timestamp: `2026-04-23T16:33:17.246106`


## Run Config
```json
{
  "dtype": "fp16",
  "batch_sizes": [
    1,
    2
  ],
  "seq_lens": [
    32,
    64,
    128,
    256
  ],
  "max_new_tokens": 8,
  "warmup": 2,
  "repeat": 5,
  "vocab_size": 32000,
  "max_seq_len": 512,
  "hidden_size": 256,
  "num_layers": 2,
  "num_heads": 4,
  "out_dir": "benchmarks/results",
  "run_name": "fp16_seq_scaling",
  "seed": 0,
  "run_id": "20260423_163317_fp16_bs1-2_seq32-64-128-256_nt8_h256_L2_H4_fp16_seq_scaling",
  "timestamp": "2026-04-23T16:33:17.246106",
  "device": "cuda"
}
```


## Metrics
- `prefill_ms`: latency of one forward pass over the input prompt.

- `decode_latency_s`: total latency to generate `max_new_tokens` with naive no-cache decoding.

- `tokens/s`: aggregate generated tokens per second.

- `TPOT_ms`: time per output token in milliseconds.

- `peak_alloc_MB`: PyTorch peak allocated GPU memory.

- `peak_reserved_MB`: PyTorch peak reserved GPU memory.


## Results
| dtype | batch | seq_len | new_tokens | prefill_ms | decode_latency_s | tokens/s | TPOT_ms | peak_alloc_MB | peak_reserved_MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp16 | 1 | 32 | 8 | 1.71 | 0.0092 | 866.11 | 1.15 | 49.1 | 58.0 |
| fp16 | 1 | 64 | 8 | 1.09 | 0.0132 | 608.18 | 1.64 | 53.0 | 78.0 |
| fp16 | 1 | 128 | 8 | 1.37 | 0.0116 | 688.63 | 1.45 | 60.9 | 78.0 |
| fp16 | 1 | 256 | 8 | 1.16 | 0.0143 | 560.16 | 1.79 | 76.6 | 110.0 |
| fp16 | 2 | 32 | 8 | 1.04 | 0.0142 | 1124.24 | 0.89 | 53.8 | 78.0 |
| fp16 | 2 | 64 | 8 | 2.72 | 0.0138 | 1156.32 | 0.86 | 61.7 | 78.0 |
| fp16 | 2 | 128 | 8 | 2.67 | 0.0148 | 1082.27 | 0.92 | 77.4 | 128.0 |
| fp16 | 2 | 256 | 8 | 1.49 | 0.0151 | 1058.76 | 0.94 | 108.8 | 160.0 |

## Initial Analysis
1. This benchmark establishes a no-cache autoregressive decoding baseline.

2. In no-cache decoding, every generated token recomputes the full sequence, so decode latency is expected to increase with longer sequence length and output length.

3. Larger batch sizes may improve aggregate tokens/s by increasing GPU utilization, but can also increase latency and memory usage.

4. FP16 is expected to reduce memory usage and may improve throughput on Tensor Core capable GPUs.

5. These results will be compared with KV-cache decoding in later phases.


## Notes for Later Comparison
- C2/C3 should implement KV-cache decode and compare TPOT against this no-cache baseline.

- C6 can compare FP32/FP16/INT8 or other quantization modes.

- C8 can evaluate batching and serving-level scheduling.
