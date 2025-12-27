import argparse
from pathlib import Path
import pandas as pd


def canon_pair(a: pd.Series, b: pd.Series) -> pd.Series:
    a = a.astype(str).str.strip()
    b = b.astype(str).str.strip()
    lo = a.where(a <= b, b)
    hi = b.where(a <= b, a)
    return lo + "||" + hi


def find_gt_dir(base_dir: Path) -> Path:
    candidates = [
        base_dir / "final_splits" / "raw_sets",
        base_dir.parent / "final_splits" / "raw_sets",
        base_dir / "final_splits",
        base_dir.parent / "final_splits"
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Non trovo la cartella del Ground Truth (final_splits o final_splits/raw_sets)."
    )


def load_gt_pairs(gt_csv: Path) -> tuple[dict, int]:
    print(f"   Caricamento GT da: {gt_csv}")
    df = pd.read_csv(gt_csv, dtype=str)
    
    need = {"left_id", "right_id", "label"}
    if not need.issubset(df.columns):
        if {"id1", "id2", "label"}.issubset(df.columns):
             df = df.rename(columns={"id1": "left_id", "id2": "right_id"})
        else:
            raise ValueError(f"GT file {gt_csv} deve contenere {sorted(need)}")

    key = canon_pair(df["left_id"], df["right_id"])
    lab = pd.to_numeric(df["label"], errors="coerce").fillna(-1).astype(int)

    gt_map = {}
    for k, y in zip(key.tolist(), lab.tolist()):
        if y not in (0, 1):
            continue
        prev = gt_map.get(k)
        if prev is None:
            gt_map[k] = y
        else:
            gt_map[k] = 1 if (prev == 1 or y == 1) else 0

    pos_total = sum(1 for v in gt_map.values() if v == 1)
    return gt_map, pos_total


def find_pairs_file(strategy_dir: Path, split: str) -> Path | None:
    patterns = [
        f"*{split}*__pairs.csv",
        f"*{split}*pairs*.csv",
        f"{split}__pairs.csv",
        f"{split}.csv",
    ]
    for pat in patterns:
        hits = sorted(strategy_dir.glob(pat))
        if hits:
            hits = sorted(hits, key=lambda p: p.stat().st_size, reverse=True)
            return hits[0]
    return None


def eval_strategy_split(pairs_csv: Path, gt_map: dict, gt_pos_total: int, chunksize: int) -> dict:
    total_candidate = 0
    labeled = 0
    unknown = 0
    tp = 0
    fp = 0

    for chunk in pd.read_csv(pairs_csv, dtype=str, chunksize=chunksize):

        k = canon_pair(chunk["left_id"], chunk["right_id"])
        total_candidate += len(k)

        labels = k.map(gt_map)
        
        is_labeled = labels.notna()
        labeled += int(is_labeled.sum())
        unknown += int((~is_labeled).sum())

        lab_int = pd.to_numeric(labels[is_labeled], errors="coerce").fillna(-1).astype(int)
        tp += int((lab_int == 1).sum())
        fp += int((lab_int == 0).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / gt_pos_total if gt_pos_total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "pairs_file": str(pairs_csv),
        "total_candidate_pairs": total_candidate,
        "labeled_pairs_in_gt": labeled,
        "unknown_pairs_not_in_gt": unknown,
        "gt_positive_pairs_total": gt_pos_total,
        "TP": tp,
        "FP": fp,
        "precision_on_labeled": precision,
        "recall_vs_gt_positives": recall,
        "f1": f1,
    }


def format_int(x: int) -> str:
    return f"{x:,}"


def write_stats_md(out_md: Path, results: dict, gt_dir: Path) -> None:
    lines = []
    lines.append("# Blocking evaluation (GT-based)\n\n")
    lines.append(f"- `blocked_sets/` scanned under: `{out_md.parent}`\n")
    lines.append(f"- Ground truth directory: `{gt_dir}`\n\n")
    lines.append("Legenda metriche:\n")
    lines.append("- **Precision**: TP / (TP + FP) calcolata *solo* sulle candidate pairs presenti nella GT (labeled subset).\n")
    lines.append("- **Recall** (pair completeness): TP / (tutte le coppie positive nella GT dello split).\n")
    lines.append("- Le candidate pairs non presenti nella GT sono marcate come **unknown** e non entrano in precision.\n\n")

    for strat, per_split in results.items():
        lines.append(f"## Strategy: `{strat}`\n\n")
        lines.append("| split | candidate pairs | labeled in GT | unknown | GT positives | TP | FP | Precision | Recall | F1 |\n")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for split in ["train", "val", "test"]:
            r = per_split.get(split)
            if not r:
                lines.append(f"| {split} | _missing_ |  |  |  |  |  |  |  |  |\n")
                continue
            lines.append(
                f"| {split} | {format_int(r['total_candidate_pairs'])} | {format_int(r['labeled_pairs_in_gt'])} | "
                f"{format_int(r['unknown_pairs_not_in_gt'])} | {format_int(r['gt_positive_pairs_total'])} | "
                f"{format_int(r['TP'])} | {format_int(r['FP'])} | {r['precision_on_labeled']:.4f} | "
                f"{r['recall_vs_gt_positives']:.4f} | {r['f1']:.4f} |\n"
            )
        lines.append("\n")
    
    out_md.write_text("".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=".")
    ap.add_argument("--blocked_sets", default="blocked_sets")
    ap.add_argument("--out_md", default=None)
    ap.add_argument("--chunksize", type=int, default=250_000)
    args = ap.parse_args()

    base_dir = Path(args.base_dir).resolve()
    blocked_root = (base_dir / args.blocked_sets).resolve()
    
    if not blocked_root.exists():
        raise FileNotFoundError(f"Non trovo la cartella blocked_sets: {blocked_root}")

    gt_dir = find_gt_dir(base_dir)
    print(f"Cartella Ground Truth trovata: {gt_dir}")
    
    gt_files = {
        "train": gt_dir / "train.csv",
        "val": gt_dir / "val.csv",
        "test": gt_dir / "test.csv",
    }
    for s, p in gt_files.items():
        if not p.exists():
            raise FileNotFoundError(f"Non trovo GT per {s}: {p}")

    out_md = Path(args.out_md).resolve() if args.out_md else (blocked_root / "stats.md")

    gt_by_split = {}
    for split, p in gt_files.items():
        gt_map, gt_pos_total = load_gt_pairs(p)
        gt_by_split[split] = (gt_map, gt_pos_total)
        print(f"   [GT {split}] Positivi totali: {gt_pos_total}")

    results = {}

    for strat_dir in sorted([p for p in blocked_root.iterdir() if p.is_dir()]):
        strat_name = strat_dir.name
        print(f"\nValutazione Strategia: {strat_name}")
        results[strat_name] = {}
        
        for split in ["train", "val", "test"]:
            pairs_path = find_pairs_file(strat_dir, split)
            if pairs_path is None:
                print(f"   Skip {split}: file non trovato.")
                continue
            
            gt_map, gt_pos_total = gt_by_split[split]
            res = eval_strategy_split(pairs_path, gt_map, gt_pos_total, chunksize=args.chunksize)
            results[strat_name][split] = res
            print(f"   -> {split}: Recall={res['recall_vs_gt_positives']:.4f}, Cand={res['total_candidate_pairs']}")

    write_stats_md(out_md, results, gt_dir)
    print(f"\n[OK] Report salvato in: {out_md}")


if __name__ == "__main__":
    main()