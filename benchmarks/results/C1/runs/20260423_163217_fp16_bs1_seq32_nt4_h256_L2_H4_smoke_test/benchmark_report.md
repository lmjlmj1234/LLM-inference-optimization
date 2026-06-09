# C1 Offline Tiny Transformer CUDA Baseline Report
- Time: 2026-04-23 16:32:18.105923

- Model: randomly initialized decoder-only tiny transformer
- Backend: PyTorch CUDA
- Note: This benchmark does not require internet or Hugging Face model download.


## Run Metadata
- Run ID: `20260423_163217_fp16_bs1_seq32_nt4_h256_L2_H4_smoke_test`

- Run name: `smoke_test`

- Timestamp: `2026-04-23T16:32:17.315511`


## Run Config
```json
{
  "dtype": "fp16",
  "batch_sizes": [
    1
  ],
  "seq_lens": [
    32
  ],
  "max_new_tokens": 4,
  "warmup": 2,
  "repeat": 2,
  "vocab_size": 32000,
  "max_seq_len": 512,
  "hidden_size": 256,
  "num_layers": 2,
  "num_heads": 4,
  "out_dir": "benchmarks/results",
  "run_name": "smoke_test",
  "seed": 0,
  "run_id": "20260423_163217_fp16_bs1_seq32_nt4_h256_L2_H4_smoke_test",
  "timestamp": "2026-04-23T16:32:17.315511",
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
| fp16 | 1 | 32 | 4 | 3.37 | 0.0082 | 490.49 | 2.04 | 48.6 | 58.0 |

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
