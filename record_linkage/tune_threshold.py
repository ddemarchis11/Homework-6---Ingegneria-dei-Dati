from __future__ import annotations

import os
import argparse
import json
import itertools
from datetime import datetime

import numpy as np
import pandas as pd
import recordlinkage as rl

import linkage_rules
from linkage_rules import EXACT_FIELDS

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    def tqdm(iterable=None, total=None, desc=None, **kwargs):
        return iterable


def load_split(
    base_dir: str,
    split: str,
    left_name: str = "left_table.csv",
    right_name: str = "right_table.csv",
    cand_name: str = "candidate_pairs.csv",
    labeled_name: str = "pairs_with_label.csv",
):
    split_dir = os.path.join(base_dir, split)
    if not os.path.isdir(split_dir):
        return None

    print(f"[{split.upper()}] Loading data from {split_dir}...")

    df_left = pd.read_csv(os.path.join(split_dir, left_name), dtype={"left_id": "string"})
    df_right = pd.read_csv(os.path.join(split_dir, right_name), dtype={"right_id": "string"})
    df_cand = pd.read_csv(os.path.join(split_dir, cand_name), dtype={"left_id": "string", "right_id": "string"})

    lab_path = os.path.join(split_dir, labeled_name)
    if not os.path.exists(lab_path):
        raise ValueError(f"[{split}] File etichette mancante: {labeled_name}")
    df_lab = pd.read_csv(lab_path, dtype={"left_id": "string", "right_id": "string"})

    if "left_id" in df_left.columns:
        df_left = df_left.set_index("left_id")
    if "right_id" in df_right.columns:
        df_right = df_right.set_index("right_id")

    candidate_links = pd.MultiIndex.from_frame(df_cand[["left_id", "right_id"]].drop_duplicates())

    if "label" not in df_lab.columns:
        raise ValueError(f"[{split}] pairs_with_label.csv missing label column")

    gt = pd.MultiIndex.from_frame(
        df_lab.loc[df_lab["label"] == 1, ["left_id", "right_id"]].drop_duplicates()
    )

    required_cols = {"price", "mileage", "model_norm_full", "listing_date", "color", "latitude", "longitude"}
    required_cols.update(EXACT_FIELDS)

    check_missing_cols(df_left, required_cols, "Left")
    check_missing_cols(df_right, required_cols, "Right")

    return {
        "df_left": df_left,
        "df_right": df_right,
        "candidate_links": candidate_links,
        "gt": gt,
    }


def check_missing_cols(df: pd.DataFrame, required: set[str], side: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[{side}] Missing columns: {missing}")


def blocking_recall(gt_links: pd.MultiIndex, candidate_links: pd.MultiIndex) -> float:
    if gt_links is None or len(gt_links) == 0:
        return float("nan")
    return len(set(gt_links).intersection(set(candidate_links))) / len(gt_links)


def eval_metrics(gt: pd.MultiIndex, pred: pd.MultiIndex) -> tuple[float, float, float]:
    p = rl.precision(gt, pred)
    r = rl.recall(gt, pred)
    f1 = rl.fscore(gt, pred)
    return p, r, f1


def confusion_counts(gt: pd.MultiIndex, pred: pd.MultiIndex, n_cand: int) -> dict:
    gt_set = set(gt)
    pred_set = set(pred)
    tp = len(gt_set & pred_set)
    fn = len(gt_set - pred_set)
    fp = len(pred_set - gt_set)
    tn = n_cand - tp - fn - fp
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def make_report(strategy_name: str, results_by_split: dict, used_params: dict, out_path: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = []
    md.append(f"# Record Linkage Report — {strategy_name}\n\n")
    md.append(f"- Generated: **{now}**\n")
    md.append(f"- Output File: `{out_path}`\n\n")

    md.append("## Parametri Usati\n")
    md.append("```json\n")
    md.append(json.dumps(used_params, indent=2))
    md.append("\n```\n\n")

    md.append("## Risultati per Split\n")

    for split, res in results_by_split.items():
        md.append(f"### {split.upper()}\n\n")
        md.append(f"- Records Left/Right: **{res['n_left']} / {res['n_right']}**\n")
        md.append(f"- Candidate Pairs: **{res['n_cand']}**\n")
        md.append(f"- Ground Truth (Matches): **{res['n_gt']}**\n")
        md.append(f"- Predicted Matches: **{res['n_pred']}**\n")
        md.append(f"- Blocking Recall: {res['blocking_recall']:.2%}\n\n")

        md.append("| Metric | Value |\n")
        md.append("|---|---:|\n")
        md.append(f"| Precision | {res['precision']:.4f} |\n")
        md.append(f"| Recall | {res['recall']:.4f} |\n")
        md.append(f"| F1 Score | {res['f1']:.4f} |\n\n")

        md.append("#### Confusion Counts\n")
        md.append("```text\n")
        md.append(f"TP={res['cm']['tp']}  FP={res['cm']['fp']}  FN={res['cm']['fn']}  TN={res['cm']['tn']}\n")
        md.append("\n```\n\n")
        md.append("---\n")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(md))


def build_grid_from_train_params() -> dict:
    return {
        "T_TIME_THRESHOLD": [7.0, 14.0, 30.0, 60.0],
        "TH_PRICE_NEAR": [0.03, 0.04, 0.05, 0.06],
        "TH_MILEAGE_NEAR": [0.03, 0.04, 0.05, 0.06],
        "TH_PRICE_FAR": [0.15, 0.20, 0.25, 0.30],
        "TH_MILEAGE_FAR": [0.10, 0.15, 0.20, 0.25],
        "TH_GEO_MAX_KM": [5.0, 10.0, 15.0, 25.0],
        "TH_MODEL_COSINE": [0.70, 0.75, 0.80, 0.85, 0.90],
        "MIN_MATCH_SCORE": [0.60, 0.65, 0.70, 0.75, 0.80],
    }


def stratified_sample_links(
    candidate_links: pd.MultiIndex,
    gt_links: pd.MultiIndex,
    sample_n: int,
    seed: int,
) -> tuple[pd.MultiIndex, pd.MultiIndex]:
    if sample_n <= 0 or sample_n >= len(candidate_links):
        gt_in_cand = gt_links.intersection(candidate_links)
        return candidate_links, gt_in_cand

    rng = np.random.default_rng(seed)

    gt_in_cand = gt_links.intersection(candidate_links)
    cand_set = set(candidate_links)
    gt_set = set(gt_in_cand)
    neg_set = cand_set - gt_set

    n_cand = len(candidate_links)
    prevalence = (len(gt_in_cand) / n_cand) if n_cand else 0.0

    min_pos = min(len(gt_in_cand), max(1, min(2000, sample_n // 5)))
    n_pos = int(round(sample_n * prevalence))
    n_pos = max(n_pos, min_pos)
    n_pos = min(n_pos, sample_n, len(gt_in_cand))

    n_neg = sample_n - n_pos
    n_neg = min(n_neg, len(neg_set))
    if n_neg < sample_n - n_pos:
        n_pos = min(sample_n - n_neg, len(gt_in_cand))

    gt_arr = np.array(list(gt_in_cand), dtype=object)
    neg_arr = np.array(list(neg_set), dtype=object)

    pos_pick = gt_arr[rng.choice(len(gt_arr), size=n_pos, replace=False)] if n_pos > 0 else np.empty((0,), dtype=object)
    neg_pick = neg_arr[rng.choice(len(neg_arr), size=n_neg, replace=False)] if n_neg > 0 else np.empty((0,), dtype=object)

    picked = np.concatenate([pos_pick, neg_pick], axis=0)
    rng.shuffle(picked)

    sampled_links = pd.MultiIndex.from_tuples([tuple(x) for x in picked], names=candidate_links.names)
    sampled_gt = gt_in_cand.intersection(sampled_links)
    return sampled_links, sampled_gt


def restrict_tables_to_links(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    links: pd.MultiIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    left_ids = pd.Index(links.get_level_values(0).unique())
    right_ids = pd.Index(links.get_level_values(1).unique())
    df_left_sub = df_left.loc[df_left.index.intersection(left_ids)]
    df_right_sub = df_right.loc[df_right.index.intersection(right_ids)]
    return df_left_sub, df_right_sub


def tune_on_train(
    train_bundle: dict,
    grid: dict,
    objective: str = "f1",
    min_recall: float | None = None,
    max_evals: int | None = None,
    sample_n: int | None = None,
    sample_seed: int = 42,
) -> tuple[dict, dict]:
    base_params = linkage_rules.TRAIN_PARAMS.copy()

    cand_links = train_bundle["candidate_links"]
    gt_links = train_bundle["gt"]

    if sample_n is not None:
        cand_links, gt_links = stratified_sample_links(cand_links, gt_links, sample_n=sample_n, seed=sample_seed)

    df_left, df_right = restrict_tables_to_links(train_bundle["df_left"], train_bundle["df_right"], cand_links)

    features = linkage_rules.compute_features(df_left, df_right, cand_links)

    keys = list(grid.keys())

    total = 1
    for k in keys:
        total *= len(grid[k])
    if max_evals is not None:
        total = min(total, max_evals)

    combos = itertools.product(*[grid[k] for k in keys])
    if max_evals is not None:
        combos = itertools.islice(combos, max_evals)

    it = tqdm(combos, total=total, desc="tune", unit="cfg")

    best_params = None
    best_metrics = None
    best_score = None

    for values in it:
        overrides = dict(zip(keys, values))

        linkage_rules.TRAIN_PARAMS.clear()
        linkage_rules.TRAIN_PARAMS.update(base_params)
        linkage_rules.TRAIN_PARAMS.update(overrides)

        pred = linkage_rules.classify_with_rules(features)

        p, r, f1 = eval_metrics(gt_links, pred)
        if min_recall is not None and r < min_recall:
            if hasattr(it, "set_postfix"):
                it.set_postfix({"p": f"{p:.3f}", "r": f"{r:.3f}", "f1": f"{f1:.3f}", "best": f"{best_score:.3f}" if best_score is not None else "—"})
            continue

        cm = confusion_counts(gt_links, pred, len(cand_links))

        if objective == "precision":
            score = p
        elif objective == "recall":
            score = r
        else:
            score = f1

        if best_score is None or score > best_score:
            best_score = score
            best_params = linkage_rules.TRAIN_PARAMS.copy()
            best_metrics = {
                "precision": p,
                "recall": r,
                "f1": f1,
                "n_pred": len(pred),
                **cm,
                "n_cand": len(cand_links),
                "n_gt": len(gt_links),
            }

        if hasattr(it, "set_postfix"):
            it.set_postfix({"p": f"{p:.3f}", "r": f"{r:.3f}", "f1": f"{f1:.3f}", "best": f"{best_score:.3f}" if best_score is not None else "—"})

    if best_params is None or best_metrics is None:
        raise RuntimeError("tuning failed")

    linkage_rules.TRAIN_PARAMS.clear()
    linkage_rules.TRAIN_PARAMS.update(best_params)
    return best_params, best_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--out", default=None)

    parser.add_argument("--left", default="left_table.csv")
    parser.add_argument("--right", default="right_table.csv")
    parser.add_argument("--candidates", default="candidate_pairs.csv")
    parser.add_argument("--labeled", default="pairs_with_label.csv")

    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--objective", choices=["f1", "precision", "recall"], default="f1")
    parser.add_argument("--min_recall", type=float, default=None)
    parser.add_argument("--max_evals", type=int, default=None)

    parser.add_argument("--tune_sample_n", type=int, default=30000)
    parser.add_argument("--tune_sample_seed", type=int, default=42)

    args = parser.parse_args()

    base_dir = os.path.join(args.data_root, args.strategy)
    out_path = args.out or os.path.join("reports", f"{args.strategy}_results.md")

    if args.tune:
        train_bundle = load_split(
            base_dir,
            "train",
            left_name=args.left,
            right_name=args.right,
            cand_name=args.candidates,
            labeled_name=args.labeled,
        )
        if train_bundle is None:
            raise RuntimeError("train split missing")

        grid = build_grid_from_train_params()

        total = 1
        for k, v in grid.items():
            total *= len(v)
        if args.max_evals is not None:
            total = min(total, args.max_evals)

        print(f"tune configs: {total}")
        best_params, best_train_metrics = tune_on_train(
            train_bundle,
            grid=grid,
            objective=args.objective,
            min_recall=args.min_recall,
            max_evals=args.max_evals,
            sample_n=args.tune_sample_n,
            sample_seed=args.tune_sample_seed,
        )

        print(json.dumps(best_params, indent=2))
        print(json.dumps(best_train_metrics, indent=2))

        os.makedirs("reports", exist_ok=True)
        best_path = os.path.join("reports", f"{args.strategy}_best_params.json")
        with open(best_path, "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=2)

    results_by_split = {}

    for split in ["train", "val", "test"]:
        try:
            bundle = load_split(
                base_dir,
                split,
                left_name=args.left,
                right_name=args.right,
                cand_name=args.candidates,
                labeled_name=args.labeled,
            )
            if bundle is None:
                continue
        except Exception as e:
            print(f"Skipping {split}: {e}")
            continue

        features = linkage_rules.compute_features(bundle["df_left"], bundle["df_right"], bundle["candidate_links"])
        pred_links = linkage_rules.classify_with_rules(features)

        p, r, f1 = eval_metrics(bundle["gt"], pred_links)
        b_rec = blocking_recall(bundle["gt"], bundle["candidate_links"])
        cm = confusion_counts(bundle["gt"], pred_links, len(bundle["candidate_links"]))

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
        raise RuntimeError("no valid splits")

    make_report(args.strategy, results_by_split, linkage_rules.TRAIN_PARAMS, out_path)
    print(out_path)


if __name__ == "__main__":
    main()
