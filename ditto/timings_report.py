import os
import time
import math
import argparse
import inspect
from datetime import datetime
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from ditto_light.dataset import DittoDataset
from ditto_light.ditto import DittoModel

LM_ALIASES = {
    "distilbert": "distilbert",
    "roberta": "roberta",
    "bert": "bert",
}

def set_env() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def resolve_lm(lm: str) -> str:
    return LM_ALIASES.get(lm.lower(), lm)

def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def filter_kwargs_for_callable(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return kwargs

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs 

    allowed = set(params.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}

def extract_state_dict(ckpt_obj: object) -> dict:
    if isinstance(ckpt_obj, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                return ckpt_obj[key]
        if any(torch.is_tensor(v) for v in ckpt_obj.values()):
            return ckpt_obj
    raise ValueError("Checkpoint non contiene uno state_dict riconoscibile.")

def strip_module_prefix(sd: dict) -> dict:
    return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}

def smart_load_checkpoint(model: torch.nn.Module, model_pt: str) -> None:
    print(f"[INFO] Loading checkpoint: {model_pt}")
    if not os.path.exists(model_pt):
        raise FileNotFoundError(f"Il file del modello non esiste: {model_pt}")

    ckpt = torch.load(model_pt, map_location="cpu")
    sd = strip_module_prefix(extract_state_dict(ckpt))
    inc = model.load_state_dict(sd, strict=False)

    missing = getattr(inc, "missing_keys", [])
    unexpected = getattr(inc, "unexpected_keys", [])

    if missing:
        print("[WARN] missing_keys (first 20):", missing[:20])
    if unexpected:
        print("[WARN] unexpected_keys (first 20):", unexpected[:20])
    if not missing and not unexpected:
        print("[INFO] load_state_dict OK (no missing/unexpected keys)")

def build_loader(dataset: Any, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    collate = None
    for attr in ("pad", "collate_fn", "collate", "collate_batch"):
        if hasattr(dataset, attr) and callable(getattr(dataset, attr)):
            collate = getattr(dataset, attr)
            break

    pin = (device.type == "cuda")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        collate_fn=collate,
    )

def to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=(device.type == "cuda"))
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        out = [to_device(x, device) for x in obj]
        return type(obj)(out)
    return obj

def infer_bs_from_batch(batch: Any) -> int:
    if isinstance(batch, dict):
        if "labels" in batch and torch.is_tensor(batch["labels"]):
            return int(batch["labels"].size(0))
        for v in batch.values():
            if torch.is_tensor(v) and v.ndim >= 1:
                return int(v.size(0))
        return 1

    if isinstance(batch, (list, tuple)) and len(batch) > 0:
        if torch.is_tensor(batch[-1]) and batch[-1].ndim >= 1:
            return int(batch[-1].size(0))
        for x in batch:
            if torch.is_tensor(x) and x.ndim >= 1:
                return int(x.size(0))
        return 1

    if torch.is_tensor(batch) and batch.ndim >= 1:
        return int(batch.size(0))

    return 1

@torch.no_grad()
def run_timing(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    warmup_batches: int = 5,
    max_batches: Optional[int] = 200,
    use_amp: bool = False,
) -> Dict[str, Any]:
    model.eval()

    t_load: List[float] = []
    t_h2d: List[float] = []
    t_fwd: List[float] = []
    t_total: List[float] = []

    n_examples = 0
    n_batches = 0

    it = iter(loader)

    autocast_ctx = torch.cuda.amp.autocast if (device.type == "cuda" and use_amp) else nullcontext

    limit = len(loader)
    if max_batches is not None:
        limit = min(limit, max_batches)

    pbar = tqdm(total=limit, desc="[TIMING]", unit="batch", dynamic_ncols=True)

    sync_if_cuda(device)

    t_start_load = time.perf_counter()

    for i in range(limit):
        try:
            batch = next(it)
        except StopIteration:
            break

        t_end_load = time.perf_counter()
        dt_load = t_end_load - t_start_load

        t_start_h2d = time.perf_counter()
        batch = to_device(batch, device)
        sync_if_cuda(device)
        t_end_h2d = time.perf_counter()
        dt_h2d = t_end_h2d - t_start_h2d

        t_start_fwd = time.perf_counter()
        with autocast_ctx():
            if isinstance(batch, dict):
                fwd_batch = {k: v for k, v in batch.items() if k != "labels"}
                _ = model(**fwd_batch)

            elif isinstance(batch, (list, tuple)):
                if len(batch) == 2 and isinstance(batch[0], dict):
                    x, _y = batch
                    fwd_x = {k: v for k, v in x.items() if k != "labels"}
                    _ = model(**fwd_x)
                else:
                    if len(batch) >= 2 and torch.is_tensor(batch[-1]):
                        inputs = batch[:-1]
                    else:
                        inputs = batch
                    _ = model(*inputs)

            else:
                _ = model(batch)

        sync_if_cuda(device)
        t_end_fwd = time.perf_counter()
        dt_fwd = t_end_fwd - t_start_fwd

        dt_total = dt_load + dt_h2d + dt_fwd

        if i >= warmup_batches:
            t_load.append(dt_load)
            t_h2d.append(dt_h2d)
            t_fwd.append(dt_fwd)
            t_total.append(dt_total)

            bs = infer_bs_from_batch(batch)
            n_examples += bs
            n_batches += 1

        pbar.update(1)

        t_start_load = time.perf_counter()

    pbar.close()

    measured_time = float(sum(t_total))
    if measured_time > 0:
        thr_ex = n_examples / measured_time
        thr_ba = n_batches / measured_time
    else:
        thr_ex = 0.0
        thr_ba = 0.0

    return {
        "t_load_s": t_load,
        "t_h2d_s": t_h2d,
        "t_fwd_s": t_fwd,
        "t_total_s": t_total,
        "n_batches_measured": n_batches,
        "n_examples_measured_approx": n_examples,
        "time_measured_s": measured_time,
        "throughput_examples_per_s": thr_ex,
        "throughput_batches_per_s": thr_ba,
    }

def percentiles(xs: List[float], ps=(50, 90, 95, 99)) -> Dict[int, float]:
    if not xs:
        return {p: 0.0 for p in ps}
    ys = sorted(xs)
    out = {}
    n = len(ys)
    for p in ps:
        k = max(0, min(n - 1, int(math.ceil((p / 100) * n) - 1)))
        out[p] = ys[k]
    return out

def summarize_times_dict(times_s: List[float]) -> Dict[str, float]:
    if not times_s:
        return {
            "mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0, "p95_ms": 0.0,
            "p99_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "n": 0,
        }
    m = sum(times_s) / len(times_s)
    mx = max(times_s)
    mn = min(times_s)
    p = percentiles(times_s, ps=(50, 90, 95, 99))
    return {
        "mean_ms": m * 1000.0,
        "p50_ms": p[50] * 1000.0,
        "p90_ms": p[90] * 1000.0,
        "p95_ms": p[95] * 1000.0,
        "p99_ms": p[99] * 1000.0,
        "min_ms": mn * 1000.0,
        "max_ms": mx * 1000.0,
        "n": len(times_s),
    }

def get_hw_info(device: torch.device) -> Dict[str, str]:
    info = {
        "torch_version": torch.__version__,
        "device": str(device),
        "python_bin": os.environ.get("PYTHON", "python"),
    }
    if device.type == "cuda":
        idx = torch.cuda.current_device()
        info.update({
            "cuda_version": str(torch.version.cuda),
            "cudnn_version": str(torch.backends.cudnn.version()),
            "gpu_name": torch.cuda.get_device_name(idx),
        })
    else:
        info["cpu_info"] = "CPU run (cuda not used)"
    return info

def write_markdown_report(
    path: str,
    args: argparse.Namespace,
    stats: Dict[str, Any],
    hw: Dict[str, str],
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    s_load = summarize_times_dict(stats["t_load_s"])
    s_h2d = summarize_times_dict(stats["t_h2d_s"])
    s_fwd = summarize_times_dict(stats["t_fwd_s"])
    s_tot = summarize_times_dict(stats["t_total_s"])

    def fmt_ms(x: float) -> str:
        return f"{x:.3f}"

    def row(name: str, s: Dict[str, float]) -> str:
        return (
            f"| {name} | {fmt_ms(s['mean_ms'])} | {fmt_ms(s['p50_ms'])} | {fmt_ms(s['p90_ms'])} | "
            f"{fmt_ms(s['p95_ms'])} | {fmt_ms(s['p99_ms'])} | {fmt_ms(s['min_ms'])} | "
            f"{fmt_ms(s['max_ms'])} | {int(s['n'])} |\n"
        )

    lines: List[str] = []
    lines.append("# Timing report\n\n")
    lines.append(f"- Generated: **{now}**\n")
    lines.append(f"- Model checkpoint: `{args.model_pt}`\n")
    lines.append(f"- Test set: `{args.testset}`\n")
    lines.append(f"- LM: `{args.lm}` (resolved: `{resolve_lm(args.lm)}`)\n")
    lines.append(f"- Batch size: `{args.batch_size}`\n")
    lines.append(f"- num_workers: `{args.num_workers}`\n")
    lines.append(f"- Device: `{args.device}`\n")
    lines.append(f"- max_len: `{args.max_len}`\n")
    lines.append(f"- warmup_batches: `{args.warmup_batches}`\n")
    lines.append(f"- max_batches: `{args.max_batches}`\n")
    lines.append(f"- amp: `{args.amp}`\n")
    if args.step is not None:
        lines.append(f"- step (legacy): `{args.step}`\n")

    lines.append("\n## Throughput\n\n")
    lines.append(f"- Total measured time: **{stats['time_measured_s']:.3f} s**\n")
    lines.append(f"- Examples/s: **{stats['throughput_examples_per_s']:.2f}**\n")
    lines.append(f"- Batches/s: **{stats['throughput_batches_per_s']:.2f}**\n\n")

    lines.append("## Per-batch timing summary (ms)\n\n")
    lines.append("| Component | mean | p50 | p90 | p95 | p99 | min | max | n |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    lines.append(row("dataloader_get_batch", s_load))
    lines.append(row("host_to_device", s_h2d))
    lines.append(row("forward", s_fwd))
    lines.append(row("total", s_tot))

    lines.append("\n## Hardware\n\n")
    for k, v in hw.items():
        lines.append(f"- {k}: `{v}`\n")

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"[INFO] Markdown report written to: {os.path.abspath(path)}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Ditto Timing Script (compatible con timings_report.sh)")

    parser.add_argument("--model_pt", type=str, required=True, help="Path al file .pt del modello")
    parser.add_argument("--lm", type=str, required=True, help="Tipo di LM (es. distilbert)")
    parser.add_argument("--testset", type=str, required=True, help="Path al file di input test")
    parser.add_argument("--out_md", type=str, required=True, help="Path output report Markdown")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--step", type=float, default=None, help="Argomento legacy (ignorato)")

    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--warmup_batches", type=int, default=5)
    parser.add_argument("--max_batches", type=int, default=200, help="Numero max di batch da analizzare")
    parser.add_argument("--amp", action="store_true", help="Usa Mixed Precision (solo CUDA)")

    args = parser.parse_args()

    set_env()
    print("RUNNING FILE:", os.path.abspath(__file__))
    print("CWD:", os.getcwd())

    device = torch.device(args.device)
    print(f"[INFO] Device: {device}")

    test_path = args.testset
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test file non trovato: {test_path}")

    print(f"[INFO] Reading dataset: {test_path}")

    ds_kwargs = dict(
        path=test_path,
        lm=resolve_lm(args.lm),
        max_len=args.max_len,
        size=None,
    )
    ds_kwargs = filter_kwargs_for_callable(DittoDataset, ds_kwargs)
    dataset = DittoDataset(**ds_kwargs)

    loader = build_loader(dataset, args.batch_size, args.num_workers, device=device)
    print(f"[INFO] Loader ready. Steps approx: {len(loader)}")

    print(f"[INFO] Building model: {args.lm}")
    m_kwargs = dict(device=args.device, lm=resolve_lm(args.lm))
    m_kwargs = filter_kwargs_for_callable(DittoModel, m_kwargs)
    model = DittoModel(**m_kwargs).to(device)

    smart_load_checkpoint(model, args.model_pt)

    stats = run_timing(
        model=model,
        loader=loader,
        device=device,
        warmup_batches=args.warmup_batches,
        max_batches=args.max_batches,
        use_amp=args.amp,
    )

    hw_info = get_hw_info(device)
    write_markdown_report(args.out_md, args, stats, hw_info)


if __name__ == "__main__":
    main()
