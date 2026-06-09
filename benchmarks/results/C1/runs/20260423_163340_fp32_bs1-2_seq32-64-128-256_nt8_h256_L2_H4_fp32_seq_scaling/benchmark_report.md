# C1 Offline Tiny Transformer CUDA Baseline Report
- Time: 2026-04-23 16:33:41.543512

- Model: randomly initialized decoder-only tiny transformer
- Backend: PyTorch CUDA
- Note: This benchmark does not require internet or Hugging Face model download.


## Run Metadata
- Run ID: `20260423_163340_fp32_bs1-2_seq32-64-128-256_nt8_h256_L2_H4_fp16_seq_scaling`

- Run name: `fp16_seq_scaling`

- Timestamp: `2026-04-23T16:33:40.038611`


## Run Config
```json
{
  "dtype": "fp32",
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
  "run_id": "20260423_163340_fp32_bs1-2_seq32-64-128-256_nt8_h256_L2_H4_fp16_seq_scaling",
  "timestamp": "2026-04-23T16:33:40.038611",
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
| fp32 | 1 | 32 | 8 | 1.14 | 0.0090 | 893.51 | 1.12 | 89.1 | 114.0 |
| fp32 | 1 | 64 | 8 | 1.18 | 0.0098 | 816.41 | 1.22 | 96.9 | 114.0 |
| fp32 | 1 | 128 | 8 | 1.46 | 0.0128 | 625.19 | 1.60 | 112.6 | 162.0 |
| fp32 | 1 | 256 | 8 | 1.84 | 0.0129 | 620.22 | 1.61 | 144.0 | 194.0 |
| fp32 | 2 | 32 | 8 | 2.49 | 0.0132 | 1211.50 | 0.83 | 98.5 | 114.0 |
| fp32 | 2 | 64 | 8 | 1.40 | 0.0126 | 1272.57 | 0.79 | 115.8 | 162.0 |
| fp32 | 2 | 128 | 8 | 1.93 | 0.0150 | 1069.78 | 0.93 | 145.6 | 228.0 |
| fp32 | 2 | 256 | 8 | 3.63 | 0.0207 | 772.20 | 1.30 | 208.4 | 292.0 |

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
