import os
import argparse
import pandas as pd
import recordlinkage as rl
from datetime import datetime
from linkage_rules import run_recordlinkage

def load_split(base_dir, split, left_name="left.csv", right_name="right.csv", cand_name="candidate_pairs.csv", labeled_name="pairs_with_label.csv"):
    split_dir = os.path.join(base_dir, split)
    if not os.path.isdir(split_dir):
        return None

    left_path = os.path.join(split_dir, left_name)
    right_path = os.path.join(split_dir, right_name)
    cand_path = os.path.join(split_dir, cand_name)
    lab_path = os.path.join(split_dir, labeled_name)

    df_left = pd.read_csv(left_path, dtype={"left_id": "string"})
    df_right = pd.read_csv(right_path, dtype={"right_id": "string"})
    df_cand = pd.read_csv(cand_path, dtype={"left_id": "string", "right_id": "string"})
    df_lab = pd.read_csv(lab_path, dtype={"left_id": "string", "right_id": "string"})

    if "left_id" not in df_left.columns:
        raise ValueError(f"[{split}] left.csv missing left_id")
    if "right_id" not in df_right.columns:
        raise ValueError(f"[{split}] right.csv missing right_id")

    df_left = df_left.set_index("left_id")
    df_right = df_right.set_index("right_id")

    candidate_links = pd.MultiIndex.from_frame(df_cand[["left_id", "right_id"]].drop_duplicates())

    if "label" not in df_lab.columns:
        raise ValueError(f"[{split}] pairs_with_label.csv missing label")
    
    gt = pd.MultiIndex.from_frame(
        df_lab.loc[df_lab["label"] == 1, ["left_id", "right_id"]].drop_duplicates()
    )

    return {
        "df_left": df_left,
        "df_right": df_right,
        "candidate_links": candidate_links,
        "gt": gt,
        "paths": {"split_dir": split_dir}
    }

def blocking_recall(gt_links, candidate_links):
    if gt_links is None or len(gt_links) == 0:
        return float("nan")
    return len(gt_links.intersection(candidate_links)) / max(1, len(gt_links))

def eval_metrics(gt, pred):
    p = rl.precision(gt, pred)
    r = rl.recall(gt, pred)
    f1 = rl.fscore(gt, pred)
    cm = rl.confusion_matrix(gt, pred)
    return p, r, f1, cm

def make_report(strategy_name, results_by_split, out_path):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = []
    md.append(f"# Record Linkage — {strategy_name}\n\n")
    md.append(f"- Generated: **{now}**\n\n")

    md.append("## Risultati per split\n")

    for split, res in results_by_split.items():
        md.append(f"### {split}\n\n")
        md.append(f"- Left records: **{res['n_left']}**\n")
        md.append(f"- Right records: **{res['n_right']}**\n")
        md.append(f"- Candidate pairs: **{res['n_cand']}**\n")
        md.append(f"- GT positives: **{res['n_gt']}**\n")
        md.append(f"- Predicted matches: **{res['n_pred']}**\n")
        md.append(f"- Blocking recall: **{res['blocking_recall']:.4f}**\n\n")

        md.append("| Metric | Value |\n")
        md.append("|---|---:|\n")
        md.append(f"| Precision | {res['precision']:.4f} |\n")
        md.append(f"| Recall | {res['recall']:.4f} |\n")
        md.append(f"| F1 | {res['f1']:.4f} |\n\n")

        md.append("Confusion matrix:\n")
        md.append("```text\n")
        md.append(str(res["cm"]))
        md.append("\n```\n\n")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(md))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--out", default=None)
    parser.add_argument("--left", default="left_table.csv")
    parser.add_argument("--right", default="right_table.csv")
    parser.add_argument("--candidates", default="candidate_pairs.csv")
    parser.add_argument("--labeled", default="pairs_with_label.csv")

    args = parser.parse_args()

    base_dir = os.path.join(args.data_root, args.strategy)
    out_path = args.out or os.path.join("reports", f"{args.strategy}_recordlinkage_stats.md")

    results_by_split = {}
    for split in ["train", "val", "test"]:
        bundle = load_split(base_dir, split, args.left, args.right, args.candidates, args.labeled)
        if bundle is None:
            continue

        pred_links = run_recordlinkage(
            bundle["df_left"], 
            bundle["df_right"], 
            bundle["candidate_links"]
        )

        p, r, f1, cm = eval_metrics(bundle["gt"], pred_links)
        b_rec = blocking_recall(bundle["gt"], bundle["candidate_links"])

        results_by_split[split] = {
            "n_left": len(bundle["df_left"]),
            "n_right": len(bundle["df_right"]),
            "n_cand": len(bundle["candidate_links"]),
            "n_gt": len(bundle["gt"]),
            "n_pred": len(pred_links),
            "blocking_recall": b_rec,
            "precision": p,
            "recall": r,
            "f1": f1,
            "cm": cm,
        }

    if not results_by_split:
        raise RuntimeError(f"No splits found in {base_dir}")

    make_report(args.strategy, results_by_split, out_path)
    print(f"[OK] Report saved: {out_path}")

if __name__ == "__main__":
    main()