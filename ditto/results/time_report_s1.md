# Timing report

- Generated: **2025-12-27 11:34:47**
- Model checkpoint: `trained_models/model_S2.pt`
- Test set: `data/brand_year/test.txt`
- LM: `distilbert` (resolved: `distilbert`)
- Batch size: `32`
- num_workers: `2`
- Device: `cpu`
- max_len: `256`
- warmup_batches: `5`
- max_batches: `200`
- amp: `False`
- step (legacy): `0.01`

## Throughput

- Total measured time: **164.513 s**
- Examples/s: **37.93**
- Batches/s: **1.19**

## Per-batch timing summary (ms)

| Component | mean | p50 | p90 | p95 | p99 | min | max | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dataloader_get_batch | 0.285 | 0.278 | 0.314 | 0.349 | 0.435 | 0.233 | 0.438 | 195 |
| host_to_device | 0.009 | 0.009 | 0.010 | 0.011 | 0.054 | 0.007 | 0.061 | 195 |
| forward | 843.364 | 866.132 | 888.490 | 905.926 | 926.418 | 696.857 | 942.577 | 195 |
| total | 843.658 | 866.406 | 888.778 | 906.233 | 926.706 | 697.169 | 942.869 | 195 |

## Hardware

- torch_version: `2.9.1`
- device: `cpu`
- python_bin: `python`
- cpu_info: `CPU run (cuda not used)`
