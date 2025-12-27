#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import inspect
import json
import os
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader

# -----------------------------
# Utilities
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_cuda(device: torch.device) -> bool:
    return device.type == "cuda"


def sync_if_cuda(device: torch.device) -> None:
    if is_cuda(device):
        torch.cuda.synchronize()


def filter_kwargs_for_callable(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only kwargs accepted by fn.__init__ (or fn if callable)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs  # accepts **kwargs
    allowed = set(params.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def median(xs: List[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def mean(xs: List[float]) -> float:
    return statistics.mean(xs) if xs else float("nan")


# -----------------------------
# Ditto imports (best-effort)
# -----------------------------

def import_ditto() -> Tuple[Any, Any]:
    """
    Return (DittoDataset, DittoModel) trying common import paths.
    Adjust these if your repo uses different module names.
    """
    # Most common in ditto-light forks:
    candidates = [
        ("ditto_light.dataset", "DittoDataset", "ditto_light.model", "DittoModel"),
        ("ditto_light.dataset", "DittoDataset", "ditto_light.model", "Model"),
        ("ditto.dataset", "DittoDataset", "ditto.model", "DittoModel"),
        ("dataset", "DittoDataset", "model", "DittoModel"),
        ("dataset", "DittoDataset", "model", "Model"),
    ]

    last_err = None
    for ds_mod, ds_cls, m_mod, m_cls in candidates:
        try:
            ds_module = __import__(ds_mod, fromlist=[ds_cls])
            model_module = __import__(m_mod, fromlist=[m_cls])
            DittoDataset = getattr(ds_module, ds_cls)
            DittoModel = getattr(model_module, m_cls)
            return DittoDataset, DittoModel
        except Exception as e:
            last_err = e

    raise ImportError(
        "Impossibile importare DittoDataset/DittoModel. "
        "Controlla i path di import dentro import_ditto(). "
        f"Ultimo errore: {last_err}"
    )


# -----------------------------
# Timing data structures
# -----------------------------

@dataclass
class StepTiming:
    iter_idx: int
    batch_size: int
    dt_data: float
    dt_fwd: float
    dt_bwd: float
    dt_opt: float
    dt_total: float


# -----------------------------
# Batch handling (fix tuple/dict issues)
# -----------------------------

def infer_batch_size_from_obj(obj: Any) -> Optional[int]:
    if torch.is_tensor(obj):
        return int(obj.size(0))
    return None


def forward_model(
    model: torch.nn.Module,
    batch: Any,
    device: torch.device,
    autocast_enabled: bool,
) -> Tuple[Any, int]:
    """
    Runs forward pass robustly.
    Supports:
      - dict: model(**batch)
      - (x_dict, y)
      - (*xs, y) where xs are tensors, or a single dict, etc.
    Returns: (model_output, current_batch_size)
    """
    # Optional autocast (CUDA only, for timing you might want it)
    autocast_ctx = (
        torch.cuda.amp.autocast(enabled=autocast_enabled)
        if is_cuda(device)
        else torch.cpu.amp.autocast(enabled=False)
    )

    with autocast_ctx:
        if isinstance(batch, dict):
            # Remove labels if present
            fwd_batch = {k: v for k, v in batch.items() if k != "labels"}
            out = model(**fwd_batch)
            # batch size from first tensor value
            bs = None
            for v in fwd_batch.values():
                bs = infer_batch_size_from_obj(v)
                if bs is not None:
                    break
            return out, (bs if bs is not None else 1)

        if isinstance(batch, (list, tuple)):
            # Common case: (x, y) where x is dict
            if len(batch) == 2 and isinstance(batch[0], dict):
                x, y = batch
                fwd_x = {k: v for k, v in x.items() if k != "labels"}
                out = model(**fwd_x)
                bs = infer_batch_size_from_obj(y) or 1
                return out, bs

            # Generic: last item is label
            *xs, y = batch
            # xs = [dict]
            if len(xs) == 1 and isinstance(xs[0], dict):
                fwd_x = {k: v for k, v in xs[0].items() if k != "labels"}
                out = model(**fwd_x)
                bs = infer_batch_size_from_obj(y) or 1
                return out, bs

            # xs are positional args
            out = model(*xs)
            bs = infer_batch_size_from_obj(y) or 1
            return out, bs

        raise TypeError(f"Tipo batch non supportato: {type(batch)}")


def compute_loss_from_output(out: Any, batch: Any) -> torch.Tensor:
    """
    Try to obtain a scalar loss. Supports:
      - out.loss (HF-style)
      - out[0] being loss
      - if no loss is produced, tries BCE with labels in batch (best-effort)
    """
    # HuggingFace style
    if hasattr(out, "loss") and out.loss is not None:
        return out.loss

    # tuple/list outputs where first element is loss
    if isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
        if out[0].ndim == 0:
            return out[0]

    # If batch has labels, attempt naive BCE on logits
    labels = None
    logits = None

    # Extract labels from batch
    if isinstance(batch, dict) and "labels" in batch:
        labels = batch["labels"]
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        labels = batch[-1]

    # Extract logits from out
    if hasattr(out, "logits"):
        logits = out.logits
    elif isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[-1]):
        logits = out[-1]

    if logits is not None and labels is not None and torch.is_tensor(labels):
        labels_f = labels.float().view(-1)
        logits_f = logits.view(-1)
        return torch.nn.functional.binary_cross_entropy_with_logits(logits_f, labels_f)

    # Fallback: make a fake scalar (won't be meaningful for training, but timing works)
    if torch.is_tensor(out):
        return out.mean()
    if isinstance(out, (tuple, list)):
        for x in out:
            if torch.is_tensor(x):
                return x.mean()

    raise RuntimeError(
        "Impossibile derivare la loss dall'output del model. "
        "Se il tuo model non ritorna loss/logits, adatta compute_loss_from_output()."
    )


# -----------------------------
# Main timing routine
# -----------------------------

def build_dataset(
    DittoDataset: Any,
    path: str,
    lm: str,
    max_len: int,
    size: Optional[int],
) -> Any:
    kwargs = dict(path=path, lm=lm, max_len=max_len)
    if size is not None:
        kwargs["size"] = size
    # IMPORTANT: do NOT pass 'balance' here; and filter unknown params anyway
    kwargs = filter_kwargs_for_callable(DittoDataset, kwargs)
    return DittoDataset(**kwargs)


def get_collate_fn(dataset: Any) -> Optional[Any]:
    # Common patterns
    for attr in ["collate_fn", "collate", "collate_batch"]:
        if hasattr(dataset, attr):
            fn = getattr(dataset, attr)
            if callable(fn):
                return fn
    return None


def build_model(DittoModel: Any, lm: str, device: torch.device) -> torch.nn.Module:
    kwargs = dict(lm=lm)
    kwargs = filter_kwargs_for_callable(DittoModel, kwargs)
    model = DittoModel(**kwargs)
    model.to(device)
    model.train()
    return model


def run_timing(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    steps: int,
    warmup: int,
    lr: float,
    fp16: bool,
    grad_accum: int,
) -> List[StepTiming]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(fp16 and is_cuda(device)))

    timings: List[StepTiming] = []
    it = iter(loader)

    # prefetch first batch timing baseline
    for i in range(steps + warmup):
        # ---------------- data time ----------------
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        # Move tensors to device (recursively)
        def to_device(x: Any) -> Any:
            if torch.is_tensor(x):
                return x.to(device, non_blocking=is_cuda(device))
            if isinstance(x, dict):
                return {k: to_device(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return type(x)(to_device(v) for v in x)
            return x

        batch = to_device(batch)
        sync_if_cuda(device)
        t1 = time.perf_counter()
        dt_data = t1 - t0

        # ---------------- forward ----------------
        t2 = time.perf_counter()
        out, current_bs = forward_model(model, batch, device, autocast_enabled=(fp16 and is_cuda(device)))
        loss = compute_loss_from_output(out, batch)
        # normalize for grad accumulation
        loss_to_backprop = loss / max(1, grad_accum)
        sync_if_cuda(device)
        t3 = time.perf_counter()
        dt_fwd = t3 - t2

        # ---------------- backward ----------------
        t4 = time.perf_counter()
        if scaler.is_enabled():
            scaler.scale(loss_to_backprop).backward()
        else:
            loss_to_backprop.backward()
        sync_if_cuda(device)
        t5 = time.perf_counter()
        dt_bwd = t5 - t4

        # ---------------- optimizer step ----------------
        t6 = time.perf_counter()
        do_step = ((i + 1) % max(1, grad_accum) == 0)
        if do_step:
            if scaler.is_enabled():
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
        sync_if_cuda(device)
        t7 = time.perf_counter()
        dt_opt = t7 - t6

        dt_total = (t7 - t0)

        if i >= warmup:
            timings.append(
                StepTiming(
                    iter_idx=i - warmup,
                    batch_size=current_bs,
                    dt_data=dt_data,
                    dt_fwd=dt_fwd,
                    dt_bwd=dt_bwd,
                    dt_opt=dt_opt,
                    dt_total=dt_total,
                )
            )

    return timings


# -----------------------------
# Reporting / Saving
# -----------------------------

def summarize(timings: List[StepTiming]) -> Dict[str, float]:
    data = [t.dt_data for t in timings]
    fwd = [t.dt_fwd for t in timings]
    bwd = [t.dt_bwd for t in timings]
    opt = [t.dt_opt for t in timings]
    tot = [t.dt_total for t in timings]
    bs = [t.batch_size for t in timings]

    # Throughput = examples / second (based on total)
    # Use per-iter effective bs
    thr = []
    for t in timings:
        if t.dt_total > 0:
            thr.append(t.batch_size / t.dt_total)

    return {
        "n_steps": float(len(timings)),
        "batch_size_median": float(median(bs)),
        "dt_data_mean": mean(data),
        "dt_data_median": median(data),
        "dt_fwd_mean": mean(fwd),
        "dt_fwd_median": median(fwd),
        "dt_bwd_mean": mean(bwd),
        "dt_bwd_median": median(bwd),
        "dt_opt_mean": mean(opt),
        "dt_opt_median": median(opt),
        "dt_total_mean": mean(tot),
        "dt_total_median": median(tot),
        "throughput_mean_ex_s": mean(thr),
        "throughput_median_ex_s": median(thr),
    }


def save_csv(path: Path, timings: List[StepTiming]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iter", "batch_size", "dt_data", "dt_fwd", "dt_bwd", "dt_opt", "dt_total"])
        for t in timings:
            w.writerow([t.iter_idx, t.batch_size, t.dt_data, t.dt_fwd, t.dt_bwd, t.dt_opt, t.dt_total])


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ditto timing report (robusto per batch dict/tuple).")

    # Data / task
    p.add_argument("--task", type=str, default="", help="Nome task (solo per naming output).")
    p.add_argument("--train_path", type=str, default="", help="Path train.txt (se vuoto: data/<task>/train.txt).")
    p.add_argument("--lm", type=str, default="roberta-base", help="LM backbone.")
    p.add_argument("--max_len", type=int, default=256, help="Max token length.")
    p.add_argument("--dataset_size", type=int, default=None, help="Se supportato, limita size del dataset.")

    # Timing
    p.add_argument("--batch_size", type=int, default=16, help="Batch size.")
    p.add_argument("--steps", type=int, default=200, help="Numero step misurati.")
    p.add_argument("--warmup", type=int, default=20, help="Numero step warmup (non registrati).")
    p.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation.")
    p.add_argument("--lr", type=float, default=3e-5, help="Learning rate (solo per ottimizzatore).")

    # Device / precision
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device.")
    p.add_argument("--fp16", action="store_true", help="Usa AMP fp16 (solo CUDA).")

    # Output
    p.add_argument("--out_dir", type=str, default="timing_outputs", help="Directory output.")
    p.add_argument("--run_name", type=str, default="", help="Nome run custom (opzionale).")
    p.add_argument("--seed", type=int, default=42, help="Seed.")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)

    # Helpful debug (capisci subito quale file stai eseguendo)
    print("RUNNING FILE:", os.path.abspath(__file__))
    print("CWD:", os.getcwd())
    print("DEVICE:", device)
    if is_cuda(device):
        print("CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0))

    DittoDataset, DittoModel = import_ditto()

    # Resolve train path
    if args.train_path:
        train_path = args.train_path
    else:
        if not args.task:
            raise ValueError("Devi specificare --train_path oppure --task (per usare data/<task>/train.txt).")
        train_path = str(Path("data") / args.task / "train.txt")

    if not Path(train_path).exists():
        raise FileNotFoundError(f"Train file non trovato: {train_path}")

    print("TRAIN:", train_path)
    print("LM:", args.lm, "MAX_LEN:", args.max_len, "BS:", args.batch_size)

    dataset = build_dataset(
        DittoDataset=DittoDataset,
        path=train_path,
        lm=args.lm,
        max_len=args.max_len,
        size=args.dataset_size,
    )

    collate_fn = get_collate_fn(dataset)
    pin_memory = is_cuda(device)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,          # per timing più stabile; aumenta se vuoi misurare I/O
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=True,
    )

    model = build_model(DittoModel, lm=args.lm, device=device)

    timings = run_timing(
        model=model,
        loader=loader,
        device=device,
        steps=args.steps,
        warmup=args.warmup,
        lr=args.lr,
        fp16=args.fp16,
        grad_accum=args.grad_accum,
    )

    summary = summarize(timings)

    run_tag = args.run_name.strip() or f"{args.task or 'task'}_bs{args.batch_size}_len{args.max_len}_{device.type}"
    out_dir = Path(args.out_dir)
    csv_path = out_dir / f"{run_tag}.csv"
    json_path = out_dir / f"{run_tag}.summary.json"

    save_csv(csv_path, timings)
    save_json(
        json_path,
        {
            "timestamp": now_iso(),
            "task": args.task,
            "train_path": train_path,
            "lm": args.lm,
            "max_len": args.max_len,
            "batch_size": args.batch_size,
            "steps": args.steps,
            "warmup": args.warmup,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "device": str(device),
            "fp16": bool(args.fp16),
            "summary": summary,
        },
    )

    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"{k:>22s}: {v:.6f}" if isinstance(v, float) else f"{k:>22s}: {v}")

    print("\nSaved:")
    print("CSV :", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
