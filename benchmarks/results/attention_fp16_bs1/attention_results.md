# Attention Benchmark Raw Results## Prefill Results
| impl | bs | heads | hdim | seq | dtype | prefill_ms | qkv_mb | score_mb | prob_mb | out_mb | kv_cache_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| manual | 1 | 8 | 64 | 128 | float16 | 0.186 | 0.375 | 0.25 | 0.25 | 0.125 | 0.25 |
| sdpa | 1 | 8 | 64 | 128 | float16 | 0.065 | 0.375 | 0.25 | 0.25 | 0.125 | 0.25 |
| manual | 1 | 8 | 64 | 256 | float16 | 0.179 | 0.75 | 1.0 | 1.0 | 0.25 | 0.5 |
| sdpa | 1 | 8 | 64 | 256 | float16 | 0.047 | 0.75 | 1.0 | 1.0 | 0.25 | 0.5 |
| manual | 1 | 8 | 64 | 512 | float16 | 0.199 | 1.5 | 4.0 | 4.0 | 0.5 | 1.0 |
| sdpa | 1 | 8 | 64 | 512 | float16 | 0.078 | 1.5 | 4.0 | 4.0 | 0.5 | 1.0 |
## Decode Dynamic Cat Results
| impl | bs | heads | hdim | seq | decode_steps | dtype | decode_dynamic_ms | final_kv_cache_mb | final_score_step_mb | final_out_step_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| manual | 1 | 8 | 64 | 128 | 64 | float16 | 8.044 | 0.375 | 0.00293 | 0.000977 |
| sdpa | 1 | 8 | 64 | 128 | 64 | float16 | 4.537 | 0.375 | 0.00293 | 0.000977 |
| manual | 1 | 8 | 64 | 256 | 64 | float16 | 6.465 | 0.625 | 0.004883 | 0.000977 |
| sdpa | 1 | 8 | 64 | 256 | 64 | float16 | 4.221 | 0.625 | 0.004883 | 0.000977 |
| manual | 1 | 8 | 64 | 512 | 64 | float16 | 7.332 | 1.125 | 0.008789 | 0.000977 |
| sdpa | 1 | 8 | 64 | 512 | 64 | float16 | 4.305 | 1.125 | 0.008789 | 0.000977 |
## Decode Preallocated Results
| impl | bs | heads | hdim | seq | decode_steps | dtype | decode_prealloc_ms | final_kv_cache_mb | final_score_step_mb | final_out_step_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| manual | 1 | 8 | 64 | 128 | 64 | float16 | 7.634 | 0.375 | 0.00293 | 0.000977 |
| sdpa | 1 | 8 | 64 | 128 | 64 | float16 | 5.175 | 0.375 | 0.00293 | 0.000977 |
| manual | 1 | 8 | 64 | 256 | 64 | float16 | 7.369 | 0.625 | 0.004883 | 0.000977 |
| sdpa | 1 | 8 | 64 | 256 | 64 | float16 | 5.079 | 0.625 | 0.004883 | 0.000977 |
| manual | 1 | 8 | 64 | 512 | 64 | float16 | 7.231 | 1.125 | 0.008789 | 0.000977 |
| sdpa | 1 | 8 | 64 | 512 | 64 | float16 | 4.623 | 1.125 | 0.008789 | 0.000977 |
## Summary
| category | impl | bs | heads | hdim | seq | decode_steps | dtype | baseline_ms | optimized_ms | speedup | improvement_pct | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prefill_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 128 |  | float16 | 0.186 | 0.065 | 2.8615 | 65.05 | speedup = manual / sdpa |
| prefill_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 256 |  | float16 | 0.179 | 0.047 | 3.8085 | 73.74 | speedup = manual / sdpa |
| prefill_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 512 |  | float16 | 0.199 | 0.078 | 2.5513 | 60.8 | speedup = manual / sdpa |
| decode_dynamic_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 128 | 64 | float16 | 8.044 | 4.537 | 1.773 | 43.6 | speedup = manual / sdpa |
| decode_dynamic_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 256 | 64 | float16 | 6.465 | 4.221 | 1.5316 | 34.71 | speedup = manual / sdpa |
| decode_dynamic_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 512 | 64 | float16 | 7.332 | 4.305 | 1.7031 | 41.28 | speedup = manual / sdpa |
| decode_prealloc_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 128 | 64 | float16 | 7.634 | 5.175 | 1.4752 | 32.21 | speedup = manual / sdpa |
| decode_prealloc_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 256 | 64 | float16 | 7.369 | 5.079 | 1.4509 | 31.08 | speedup = manual / sdpa |
| decode_prealloc_manual_vs_sdpa | manual_vs_sdpa | 1 | 8 | 64 | 512 | 64 | float16 | 7.231 | 4.623 | 1.5641 | 36.07 | speedup = manual / sdpa |
| decode_dynamic_vs_prealloc | manual | 1 | 8 | 64 | 128 | 64 | float16 | 8.044 | 7.634 | 1.0537 | 5.1 | speedup = dynamic / prealloc |
| decode_dynamic_vs_prealloc | sdpa | 1 | 8 | 64 | 128 | 64 | float16 | 4.537 | 5.175 | 0.8767 | -14.06 | speedup = dynamic / prealloc |
| decode_dynamic_vs_prealloc | manual | 1 | 8 | 64 | 256 | 64 | float16 | 6.465 | 7.369 | 0.8773 | -13.98 | speedup = dynamic / prealloc |
| decode_dynamic_vs_prealloc | sdpa | 1 | 8 | 64 | 256 | 64 | float16 | 4.221 | 5.079 | 0.8311 | -20.33 | speedup = dynamic / prealloc |
| decode_dynamic_vs_prealloc | manual | 1 | 8 | 64 | 512 | 64 | float16 | 7.332 | 7.231 | 1.014 | 1.38 | speedup = dynamic / prealloc |
| decode_dynamic_vs_prealloc | sdpa | 1 | 8 | 64 | 512 | 64 | float16 | 4.305 | 4.623 | 0.9312 | -7.39 | speedup = dynamic / prealloc |
