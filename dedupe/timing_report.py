import argparse
import glob
import json
import os
import pickle
import time
from dataclasses import dataclass
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple

EPOCH = date(1970, 1, 1)


@dataclass
class Row:
    strategy: str
    mode: str
    model_path: str
    data_path: str
    sources: str
    n_pairs: int
    total_seconds: float
    ms_per_pair: float
    pairs_per_second: float
    inference_kind: str


def date_to_days(s: Any) -> Optional[float]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    d = datetime.strptime(s[:10], "%Y-%m-%d").date()
    return float((d - EPOCH).days)


def load_all_pickles(path: str) -> List[Any]:
    objs: List[Any] = []
    with open(path, "rb") as f:
        while True:
            try:
                objs.append(pickle.load(f))
            except EOFError:
                break
    if len(objs) < 2:
        raise ValueError(f"PKL non valido (attesi almeno data_model e classifier): {path}")
    return objs


def expected_fields_from_data_model(data_model: Any) -> List[str]:
    if hasattr(data_model, "field_variables"):
        fvs = getattr(data_model, "field_variables")
        out: List[str] = []
        for v in fvs:
            if hasattr(v, "field"):
                out.append(getattr(v, "field"))
        if out:
            return out
    for attr in ["fields", "field_names"]:
        if hasattr(data_model, attr):
            val = getattr(data_model, attr)
            if isinstance(val, (list, tuple)) and val and all(isinstance(x, str) for x in val):
                return list(val)
    raise AttributeError("Impossibile ricavare i nomi campo dal data_model.")


def infer_classifier_method(clf: Any) -> str:
    for m in ["predict_proba", "decision_function", "predict"]:
        if hasattr(clf, m) and callable(getattr(clf, m)):
            return m
    raise AttributeError("Classifier senza predict_proba/decision_function/predict.")


def add_derived_fields(rec: Dict[str, Any]) -> None:
    if "location" not in rec:
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        rec["location"] = (lat, lon) if (lat is not None and lon is not None) else None

    if "listing_date_days" in rec:
        v = rec.get("listing_date_days")
        if v is None or v == "":
            rec["listing_date_days"] = None
        else:
            rec["listing_date_days"] = float(v)
    else:
        if "listing_date" in rec:
            rec["listing_date_days"] = date_to_days(rec.get("listing_date"))


def ensure_all_fields(rec: Dict[str, Any], expected_fields: List[str]) -> None:
    for f in expected_fields:
        if f not in rec:
            rec[f] = None


def normalize_pair_item(item: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], dict) and isinstance(item[1], dict):
        return item[0], item[1]
    if isinstance(item, dict):
        for k1, k2 in [("record_1", "record_2"), ("left", "right"), ("a", "b")]:
            if k1 in item and k2 in item and isinstance(item[k1], dict) and isinstance(item[k2], dict):
                return item[k1], item[k2]
    raise ValueError("Formato coppia non riconosciuto nel JSON.")


def load_pairs_from_json(path: str) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw: List[Any] = []
    if isinstance(data, dict) and ("match" in data or "distinct" in data):
        if isinstance(data.get("match"), list):
            raw.extend(data["match"])
        if isinstance(data.get("distinct"), list):
            raw.extend(data["distinct"])
    elif isinstance(data, list):
        raw = data
    else:
        raise ValueError(f"JSON non supportato: {path}")

    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for it in raw:
        pairs.append(normalize_pair_item(it))
    return pairs


def pick_test_jsons(strategy_dir: str) -> List[str]:
    preferred = os.path.join(strategy_dir, "dedupe_test.json")
    if os.path.exists(preferred):
        return [preferred]

    cands = sorted(glob.glob(os.path.join(strategy_dir, "*test*.json")))
    filtered = []
    for p in cands:
        low = os.path.basename(p).lower()
        if "train" in low or "training" in low or "val" in low or "valid" in low:
            continue
        filtered.append(p)
    if filtered:
        return filtered

    cands_all = sorted(glob.glob(os.path.join(strategy_dir, "*.json")))
    filtered2 = []
    for p in cands_all:
        low = os.path.basename(p).lower()
        if "train" in low or "training" in low or "val" in low or "valid" in low:
            continue
        filtered2.append(p)
    if not filtered2:
        raise FileNotFoundError(f"Nessun JSON di test trovato in: {strategy_dir}")
    return filtered2


def run_inference(data_model: Any, clf: Any, pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Any:
    X = data_model.distances(pairs)
    m = infer_classifier_method(clf)
    return getattr(clf, m)(X)


def time_over_pairs(
    data_model: Any,
    clf: Any,
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    batch_size: Optional[int],
) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0

    _ = run_inference(data_model, clf, pairs[: min(1, n)])

    start = time.perf_counter()
    if batch_size is None or batch_size <= 0 or batch_size >= n:
        _ = run_inference(data_model, clf, pairs)
    else:
        for i in range(0, n, batch_size):
            _ = run_inference(data_model, clf, pairs[i : i + batch_size])
    end = time.perf_counter()
    return end - start


def md_table(rows: List[Row]) -> str:
    headers = [
        "strategy",
        "mode",
        "n_pairs",
        "total_s",
        "ms/pair",
        "pairs/s",
        "inference",
        "sources",
        "model_path",
    ]
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        out.append(
            "| "
            + " | ".join(
                [
                    r.strategy,
                    r.mode,
                    str(r.n_pairs),
                    f"{r.total_seconds:.6f}",
                    f"{r.ms_per_pair:.6f}",
                    f"{r.pairs_per_second:.2f}",
                    r.inference_kind,
                    r.sources.replace("|", "\\|"),
                    r.model_path.replace("|", "\\|"),
                ]
            )
            + " |"
        )
    return "\n".join(out) + "\n"


def write_md_report(path: str, rows: List[Row], meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    lines = []
    lines.append(f"# Dedupe timing report\n")
    lines.append(f"- Generated: {meta['generated_at']}\n")
    lines.append(f"- data_root: `{meta['data_root']}`\n")
    lines.append(f"- models_root: `{meta['models_root']}`\n")
    lines.append(f"- batch_size: `{meta['batch_size']}`\n")
    lines.append("\n## Results\n\n")
    lines.append(md_table(rows))

    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data_tot")
    ap.add_argument("--models-root", default="models_total")
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--strategies", nargs="*", default=["brand_fuel_transmission_year", "brand_year"])
    ap.add_argument("--modes", nargs="*", default=["linear", "nonlinear"])
    args = ap.parse_args()

    batch_size = None if args.batch_size == 0 else args.batch_size

    rows: List[Row] = []
    for strategy in args.strategies:
        data_dir = os.path.join(args.data_root, strategy)
        if not os.path.isdir(data_dir):
            continue

        test_jsons = pick_test_jsons(data_dir)
        pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for p in test_jsons:
            pairs.extend(load_pairs_from_json(p))

        for mode in args.modes:
            model_path = os.path.join(args.models_root, strategy, f"learned_settings_classifier_only__{mode}.pkl")
            if not os.path.exists(model_path):
                continue

            objs = load_all_pickles(model_path)
            data_model, clf = objs[0], objs[1]

            expected_fields = expected_fields_from_data_model(data_model)
            for a, b in pairs:
                add_derived_fields(a)
                add_derived_fields(b)
                ensure_all_fields(a, expected_fields)
                ensure_all_fields(b, expected_fields)

            clf_method = infer_classifier_method(clf)
            inference_kind = f"distances + {clf_method}"

            n_pairs = len(pairs)
            total_sec = time_over_pairs(data_model, clf, pairs, batch_size=batch_size)
            ms_per = (total_sec / n_pairs) * 1000.0 if n_pairs else 0.0
            pps = (n_pairs / total_sec) if total_sec > 0 else float("inf")

            rows.append(
                Row(
                    strategy=strategy,
                    mode=mode,
                    model_path=model_path,
                    data_path=data_dir,
                    sources=",".join([os.path.basename(x) for x in test_jsons]),
                    n_pairs=n_pairs,
                    total_seconds=total_sec,
                    ms_per_pair=ms_per,
                    pairs_per_second=pps,
                    inference_kind=inference_kind,
                )
            )

    if not rows:
        raise RuntimeError(
            "Nessun risultato: controlla che esistano:\n"
            "- data_tot/<strategy> con JSON di test\n"
            "- models_total/<strategy>/learned_settings_classifier_only__{linear,nonlinear}.pkl"
        )

    print("\n=== Timing inferenza Dedupe (JSON test) ===")
    for r in rows:
        print(
            f"- {r.strategy:30s} | {r.mode:9s} | n_pairs={r.n_pairs:7d} | "
            f"tot={r.total_seconds:.6f}s | ms/pair={r.ms_per_pair:.6f} | pairs/s={r.pairs_per_second:.2f}"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(args.report_dir, f"timing_report__{ts}.md")
    write_md_report(
        report_path,
        rows,
        meta={
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "data_root": args.data_root,
            "models_root": args.models_root,
            "batch_size": args.batch_size,
        },
    )
    print(f"\nReport Markdown salvato in: {report_path}")


if __name__ == "__main__":
    main()
