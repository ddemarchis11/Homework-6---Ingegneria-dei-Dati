import argparse
import json
import numpy as np
import dedupe
from datetime import datetime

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
        rec["location"] = (lat, lon) if (lat is not None and lon is not None) else None

    v = rec.get("listing_date_days", None)
    if v is None or v == "":
        rec["listing_date_days"] = None
    else:
        rec["listing_date_days"] = float(v)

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
    lines.append(f"- Settings: `{args.settings_path}`")
    lines.append(f"- Dataset: `{args.labeled_json_path}`")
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings_path", type=str, default="learned_settings_classifier_only")
    ap.add_argument("--labeled_json_path", type=str, default="dedupe_val.json")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--optimize", choices=["macro_f1", "f1"], default="macro_f1")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out_md", type=str, default=None, help="Path del report .md (se omesso: <dataset>_report.md)")
    args = ap.parse_args()

    with open(args.settings_path, "rb") as sf:
        model = dedupe.StaticDedupe(sf)

    pairs, labels, n_match, n_distinct = load_labeled_pairs(args.labeled_json_path)

    scored = model.score(pairs_gen_with_ids(pairs))

    left_ids = [extract_left_id(p) for p in scored["pairs"]]
    idx = np.array([int(x) for x in left_ids], dtype=int)
    y_true = labels[idx]
    y_proba = np.asarray(scored["score"], dtype=float)

    n_pairs = len(y_true)
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)

    print(f"Pairs: {n_pairs} (match={n_match} distinct={n_distinct})")
    print("ROC-AUC:", roc_auc)
    print("PR-AUC :", pr_auc)

    sweep = None
    if args.threshold is None:
        sweep = sweep_thresholds(y_true, y_proba, steps=args.steps)
        print("Best threshold (F1):      ", sweep["best_threshold_f1"], "F1:", sweep["best_f1"])
        print("Best threshold (macro-F1):", sweep["best_threshold_macro_f1"], "macro-F1:", sweep["best_macro_f1"])

        threshold = sweep["best_threshold_macro_f1"] if args.optimize == "macro_f1" else sweep["best_threshold_f1"]
        print(f"Using auto threshold ({args.optimize}):", threshold)
    else:
        threshold = float(args.threshold)
        print("Using threshold:", threshold)

    y_pred = (y_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    cls_rep = classification_report(y_true, y_pred, digits=4, zero_division=0)

    print("\n=== Metrics @ threshold ===")
    print("precision:", float(precision))
    print("recall   :", float(recall))
    print("f1       :", float(f1))

    print("\n=== Confusion matrix [[TN, FP],[FN, TP]] ===")
    print(cm)

    print("\n=== Classification report ===")
    print(cls_rep)

    if args.out_md is None:
        base = args.labeled_json_path.rsplit(".", 1)[0]
        out_md = f"{base}_report.md"
    else:
        out_md = args.out_md

    md = to_markdown_report(
        args=args,
        n_pairs=n_pairs,
        n_match=n_match,
        n_distinct=n_distinct,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        threshold=threshold,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        cm=cm,
        cls_report=cls_rep,
        sweep=sweep,
    )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"\nSaved markdown report -> {out_md}")

if __name__ == "__main__":
    main()
