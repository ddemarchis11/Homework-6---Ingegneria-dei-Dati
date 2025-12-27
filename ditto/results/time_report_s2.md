# Timing report

- Generated: **2025-12-27 11:40:02**
- Model checkpoint: `trained_models/model_S1.pt`
- Test set: `data/brand_fuel_transmission_year/test.txt`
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

- Total measured time: **165.601 s**
- Examples/s: **37.68**
- Batches/s: **1.18**

## Per-batch timing summary (ms)

| Component | mean | p50 | p90 | p95 | p99 | min | max | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dataloader_get_batch | 0.271 | 0.266 | 0.291 | 0.309 | 0.361 | 0.230 | 0.372 | 195 |
| host_to_device | 0.009 | 0.009 | 0.010 | 0.010 | 0.016 | 0.007 | 0.017 | 195 |
| forward | 848.958 | 863.338 | 882.268 | 886.290 | 920.034 | 695.441 | 920.948 | 195 |
| total | 849.237 | 863.656 | 882.554 | 886.613 | 920.285 | 695.696 | 921.258 | 195 |

## Hardware

- torch_version: `2.9.1`
- device: `cpu`
- python_bin: `python`
- cpu_info: `CPU run (cuda not used)`
