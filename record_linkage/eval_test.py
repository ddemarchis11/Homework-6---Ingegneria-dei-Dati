from __future__ import annotations

import os
import json
import argparse
from datetime import datetime

import pandas as pd
import recordlinkage as rl

import linkage_rules


def load_split(
    base_dir: str,
    split: str,
    left_name: str,
    right_name: str,
    cand_name: str,
    labeled_name: str,
):
    split_dir = os.path.join(base_dir, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Missing split dir: {split_dir}")

    df_left = pd.read_csv(os.path.join(split_dir, left_name), dtype={"left_id": "string"})
    df_right = pd.read_csv(os.path.join(split_dir, right_name), dtype={"right_id": "string"})
    df_cand = pd.read_csv(os.path.join(split_dir, cand_name), dtype={"left_id": "string", "right_id": "string"})
    df_lab = pd.read_csv(os.path.join(split_dir, labeled_name), dtype={"left_id": "string", "right_id": "string"})

    if "left_id" in df_left.columns:
        df_left = df_left.set_index("left_id")
    if "right_id" in df_right.columns:
        df_right = df_right.set_index("right_id")

    candidate_links = pd.MultiIndex.from_frame(df_cand[["left_id", "right_id"]].drop_duplicates())

    if "label" not in df_lab.columns:
        raise ValueError("pairs_with_label.csv missing label column")

    gt = pd.MultiIndex.from_frame(
        df_lab.loc[df_lab["label"] == 1, ["left_id", "right_id"]].drop_duplicates()
    )

    return df_left, df_right, candidate_links, gt


def confusion_counts(gt: pd.MultiIndex, pred: pd.MultiIndex, n_cand: int) -> dict:
    gt_set = set(gt)
    pred_set = set(pred)
    tp = len(gt_set & pred_set)
    fn = len(gt_set - pred_set)
    fp = len(pred_set - gt_set)
    tn = n_cand - tp - fn - fp
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def write_md_report(
    out_path: str,
    strategy: str,
    params_path: str,
    params: dict,
    n_left: int,
    n_right: int,
    n_cand: int,
    n_gt: int,
    n_pred: int,
    precision: float,
    recall: float,
    f1: float,
    cm: dict,
):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    md = []
    md.append(f"# Record Linkage Report — {strategy} (TEST)\n\n")
    md.append(f"- Generated: **{now}**\n")
    md.append(f"- Params file: `{params_path}`\n")
    md.append(f"- Output File: `{out_path}`\n\n")

    md.append("## Parametri Usati\n")
    md.append("```json\n")
    md.append(json.dumps(params, indent=2))
    md.append("\n```\n\n")

    md.append("## Risultati\n\n")
    md.append(f"- Records Left/Right: **{n_left} / {n_right}**\n")
    md.append(f"- Candidate Pairs: **{n_cand}**\n")
    md.append(f"- Ground Truth (Matches): **{n_gt}**\n")
    md.append(f"- Predicted Matches: **{n_pred}**\n\n")

    md.append("| Metric | Value |\n")
    md.append("|---|---:|\n")
    md.append(f"| Precision | {precision:.4f} |\n")
    md.append(f"| Recall | {recall:.4f} |\n")
    md.append(f"| F1 Score | {f1:.4f} |\n\n")

    md.append("### Confusion Counts (su candidate pairs)\n")
    md.append("```text\n")
    md.append(f"TP={cm['tp']}  FP={cm['fp']}  FN={cm['fn']}  TN={cm['tn']}\n")
    md.append("\n```\n")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(md))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--reports_dir", default="reports")

    parser.add_argument("--left", default="left_table.csv")
    parser.add_argument("--right", default="right_table.csv")
    parser.add_argument("--candidates", default="candidate_pairs.csv")
    parser.add_argument("--labeled", default="pairs_with_label.csv")

    parser.add_argument("--out", default=None)

    args = parser.parse_args()

    params_path = os.path.join(args.reports_dir, f"{args.strategy}_best_params.json")
    if not os.path.isfile(params_path):
        raise FileNotFoundError(f"Params file not found: {params_path}")

    with open(params_path, "r", encoding="utf-8") as f:
        best_params = json.load(f)

    linkage_rules.TRAIN_PARAMS.update(best_params)

    base_dir = os.path.join(args.data_root, args.strategy)
    df_left, df_right, candidate_links, gt = load_split(
        base_dir=base_dir,
        split="test",
        left_name=args.left,
        right_name=args.right,
        cand_name=args.candidates,
        labeled_name=args.labeled,
    )

    features = linkage_rules.compute_features(df_left, df_right, candidate_links)
    pred = linkage_rules.classify_with_rules(features)

    precision = rl.precision(gt, pred)
    recall = rl.recall(gt, pred)
    f1 = rl.fscore(gt, pred)

    cm = confusion_counts(gt, pred, len(candidate_links))

    out_path = args.out or os.path.join(args.reports_dir, f"{args.strategy}_test_best_report.md")

    write_md_report(
        out_path=out_path,
        strategy=args.strategy,
        params_path=params_path,
        params=best_params,
        n_left=len(df_left),
        n_right=len(df_right),
        n_cand=len(candidate_links),
        n_gt=len(gt),
        n_pred=len(pred),
        precision=precision,
        recall=recall,
        f1=f1,
        cm=cm,
    )

    print(out_path)


if __name__ == "__main__":
    main()
