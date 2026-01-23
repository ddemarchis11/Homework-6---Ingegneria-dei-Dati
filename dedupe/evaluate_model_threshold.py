import argparse
import json
import numpy as np
import dedupe
from datetime import datetime
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    f1_score,
)

def add_derived_fields(rec: dict) -> None:
    if "location" not in rec:
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        if lat is not None and lon is not None and lat != "" and lon != "":
            try:
                rec["location"] = (float(lat), float(lon))
            except ValueError:
                rec["location"] = None
        else:
            rec["location"] = None

    numeric_fields = ["price", "mileage", "year", "listing_date_days"]
    
    for field in numeric_fields:
        val = rec.get(field)
        if val is None or val == "":
            rec[field] = None
        else:
            try:
                rec[field] = float(val)
            except (ValueError, TypeError):
                rec[field] = None

def load_labeled_pairs(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    matches = data.get("match", [])
    distincts = data.get("distinct", [])
    pairs = matches + distincts
    labels = np.array([1] * len(matches) + [0] * len(distincts), dtype=int)

    for a, b in pairs:
        add_derived_fields(a)
        add_derived_fields(b)

    return pairs, labels, len(matches), len(distincts)

def pairs_gen_with_ids(pairs):
    for i, (r1, r2) in enumerate(pairs):
        yield ((str(i), r1), (f"R{i}", r2))

def extract_left_id(pair_obj) -> str:
    if isinstance(pair_obj, np.ndarray):
        return str(pair_obj[0])
    if isinstance(pair_obj, (list, tuple)) and len(pair_obj) == 2 and isinstance(pair_obj[0], (str, int)):
        return str(pair_obj[0])
    if isinstance(pair_obj, (list, tuple)) and len(pair_obj) == 2:
        left = pair_obj[0]
        if isinstance(left, (list, tuple)) and len(left) >= 1:
            return str(left[0])
    return str(pair_obj)

def sweep_thresholds(y_true: np.ndarray, y_proba: np.ndarray, steps: int = 400):
    best_f1 = (0.5, -1.0)
    best_macro = (0.5, -1.0)

    for t in np.linspace(0, 1, steps + 1):
        y_pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        if f1 > best_f1[1]:
            best_f1 = (float(t), float(f1))
        if mf1 > best_macro[1]:
            best_macro = (float(t), float(mf1))

    return {
        "best_threshold_f1": best_f1[0],
        "best_f1": best_f1[1],
        "best_threshold_macro_f1": best_macro[0],
        "best_macro_f1": best_macro[1],
    }

def to_markdown_report(
    args,
    settings_path: str,
    labeled_json_path: str,
    n_pairs: int,
    n_match: int,
    n_distinct: int,
    roc_auc: float,
    pr_auc: float,
    threshold: float,
    precision: float,
    recall: float,
    f1: float,
    cm: np.ndarray,
    cls_report: str,
    sweep: dict | None,
) -> str:
    ts = datetime.now().isoformat(timespec="seconds")
    lines = []
    lines.append(f"# Dedupe evaluation report")
    lines.append("")
    lines.append(f"- Generated: `{ts}`")
    lines.append(f"- Mode: `{args.mode}`")
    lines.append(f"- Strategy: `{args.strategy}`")
    lines.append(f"- Settings: `{settings_path}`")
    lines.append(f"- Dataset: `{labeled_json_path}`")
    lines.append(f"- Optimize: `{args.optimize}`")
    lines.append(f"- Threshold: `{threshold}`")
    lines.append("")

    lines.append("## Dataset")
    lines.append("")
    lines.append(f"- Pairs: **{n_pairs}** (match={n_match}, distinct={n_distinct})")
    lines.append("")

    lines.append("## Threshold-free metrics")
    lines.append("")
    lines.append(f"- ROC-AUC: **{roc_auc:.6f}**")
    lines.append(f"- PR-AUC: **{pr_auc:.6f}**")
    lines.append("")

    if sweep is not None:
        lines.append("## Threshold sweep")
        lines.append("")
        lines.append(f"- Best threshold (F1): **{sweep['best_threshold_f1']}**  (F1={sweep['best_f1']:.6f})")
        lines.append(f"- Best threshold (macro-F1): **{sweep['best_threshold_macro_f1']}**  (macro-F1={sweep['best_macro_f1']:.6f})")
        lines.append("")

    lines.append("## Metrics @ chosen threshold")
    lines.append("")
    lines.append(f"- Precision (class 1): **{precision:.6f}**")
    lines.append(f"- Recall (class 1): **{recall:.6f}**")
    lines.append(f"- F1 (class 1): **{f1:.6f}**")
    lines.append("")

    tn, fp = cm[0, 0], cm[0, 1]
    fn, tp = cm[1, 0], cm[1, 1]
    lines.append("## Confusion matrix")
    lines.append("")
    lines.append("| | Pred 0 | Pred 1 |")
    lines.append("|---|---:|---:|")
    lines.append(f"| True 0 | {tn} | {fp} |")
    lines.append(f"| True 1 | {fn} | {tp} |")
    lines.append("")

    lines.append("## Classification report")
    lines.append("")
    lines.append("```")
    lines.append(cls_report.strip())
    lines.append("```")
    lines.append("")
    return "\n".join(lines)

def eval_one(settings_path: str, labeled_json_path: str, optimize: str, threshold: float | None, steps: int):
    with open(settings_path, "rb") as sf:
        model = dedupe.StaticDedupe(sf)

    pairs, labels, n_match, n_distinct = load_labeled_pairs(labeled_json_path)
    scored = model.score(pairs_gen_with_ids(pairs))

    left_ids = [extract_left_id(p) for p in scored["pairs"]]
    idx = np.array([int(x) for x in left_ids], dtype=int)
    y_true = labels[idx]
    y_proba = np.asarray(scored["score"], dtype=float)

    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)

    sweep = None
    if threshold is None:
        sweep = sweep_thresholds(y_true, y_proba, steps=steps)
        thr = sweep["best_threshold_macro_f1"] if optimize == "macro_f1" else sweep["best_threshold_f1"]
    else:
        thr = float(threshold)

    y_pred = (y_proba >= thr).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    cls_rep = classification_report(y_true, y_pred, digits=4, zero_division=0)

    return {
        "n_pairs": int(len(y_true)),
        "n_match": int(n_match),
        "n_distinct": int(n_distinct),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "threshold": float(thr),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "cm": cm,
        "cls_rep": cls_rep,
        "sweep": sweep,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["linear", "nonlinear"], required=True)
    ap.add_argument("--strategies", nargs="*", default=["brand_year", "brand_fuel_transmission_year"])
    ap.add_argument("--settings_root", type=str, default="models_total")
    ap.add_argument("--json_root", type=str, default="data_tot")
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--optimize", choices=["macro_f1", "f1"], default="macro_f1")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out_dir", type=str, default="reports")
    args = ap.parse_args()

    settings_root = args.settings_root.rstrip("/\\")
    json_root = args.json_root.rstrip("/\\")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for strat in args.strategies:
        args.strategy = strat

        settings_path = f"{settings_root}/{strat}/learned_settings_classifier_only__{args.mode}.pkl"
        labeled_json_path = f"{json_root}/{strat}/dedupe_{args.split}.json"

        res = eval_one(
            settings_path=settings_path,
            labeled_json_path=labeled_json_path,
            optimize=args.optimize,
            threshold=args.threshold,
            steps=args.steps,
        )

        strat_out = out_dir / strat
        strat_out.mkdir(parents=True, exist_ok=True)

        out_md = strat_out / f"dedupe_{args.split}_report__{args.mode}.md"
        md = to_markdown_report(
            args=args,
            settings_path=settings_path,
            labeled_json_path=labeled_json_path,
            n_pairs=res["n_pairs"],
            n_match=res["n_match"],
            n_distinct=res["n_distinct"],
            roc_auc=res["roc_auc"],
            pr_auc=res["pr_auc"],
            threshold=res["threshold"],
            precision=res["precision"],
            recall=res["recall"],
            f1=res["f1"],
            cm=res["cm"],
            cls_report=res["cls_rep"],
            sweep=res["sweep"],
        )

        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md)

        print(
            strat,
            "| mode=", args.mode,
            "| split=", args.split,
            "| ROC-AUC=", f"{res['roc_auc']:.6f}",
            "| PR-AUC=", f"{res['pr_auc']:.6f}",
            "| thr=", f"{res['threshold']:.4f}",
            "| P=", f"{res['precision']:.4f}",
            "| R=", f"{res['recall']:.4f}",
            "| F1=", f"{res['f1']:.4f}",
            "| saved=", str(out_md),
        )

if __name__ == "__main__":
    main()
