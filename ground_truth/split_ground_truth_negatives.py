import random
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from collections import defaultdict, Counter
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
NEG_MULTI_FRACTION = 0.10
NEG_TRIES_PER_PAIR = 80
NEG_GLOBAL_MAX_ATTEMPTS = 5_000_000
INPUT_PATH = "data/final_pairs_positives.csv"
OUTPUT_DIR = "final_splits"

COMPARE_FIELDS_FOR_NEGS = [
    "brand", "year", "model_norm_tokens", "mileage", "price", "color",
    "transmission", "drive_type", "vehicle_type", "fuel",
    "engine_spec", "latitude", "longitude", "is_new", "salvage"
]

def _bucket_records_by_field(df: pd.DataFrame, field: str) -> Dict[Any, List[Tuple[str, str]]]:
    buckets = defaultdict(list)
    if field not in df.columns: return buckets
    s = df[["id", "vin", field]].dropna(subset=[field])
    for rid, vin, val in s.itertuples(index=False, name=None):
        buckets[val].append((str(rid), str(vin)))
    return buckets

def _eligible_bucket(bucket: List[Tuple[str, str]]) -> bool:
    if len(bucket) < 2: return False
    vins = {v for _, v in bucket}
    return len(vins) >= 2

def _sample_pair_from_bucket(bucket: List[Tuple[str, str]], rng: random.Random) -> Optional[Tuple[str, str]]:
    for _ in range(NEG_TRIES_PER_PAIR):
        id1, vin1 = rng.choice(bucket)
        id2, vin2 = rng.choice(bucket)
        if vin1 != vin2 and id1 != id2:
            return (id1, id2)
    return None

def generate_sophisticated_negatives(
    df: pd.DataFrame,
    target_count: int,
    rng: random.Random
) -> Tuple[List[Dict[str, Any]], Dict[str, int], Dict[str, int]]:
    
    if target_count <= 0 or df.empty:
        return [], {}, {}

    available_fields = [c for c in COMPARE_FIELDS_FOR_NEGS if c in df.columns]
    
    buckets_by_field = {}
    eligible_vals_by_field = {}
    for f in available_fields:
        b = _bucket_records_by_field(df, f)
        ev = [k for k, v in b.items() if _eligible_bucket(v)]
        buckets_by_field[f] = b
        eligible_vals_by_field[f] = ev

    out = []
    seen = set()
    attempts = 0
    
    multi_budget = int(round(target_count * NEG_MULTI_FRACTION))
    single_budget = target_count - multi_budget

    fields_cycle = list(available_fields)
    rng.shuffle(fields_cycle)
    
    if available_fields:
        base = single_budget // len(available_fields)
        per_field_quota = {f: base for f in available_fields}
        rem = single_budget % len(available_fields)
        for f in available_fields[:rem]: per_field_quota[f] += 1
    else:
        per_field_quota = {}
        
    remaining_quota = dict(per_field_quota)
    made_progress = True

    while made_progress and sum(remaining_quota.values()) > 0 and attempts < NEG_GLOBAL_MAX_ATTEMPTS:
        made_progress = False
        for f in fields_cycle:
            if remaining_quota.get(f, 0) <= 0: continue
            
            vals = eligible_vals_by_field.get(f, [])
            if not vals: continue
            
            val = rng.choice(vals)
            bucket = buckets_by_field[f][val]
            pair = _sample_pair_from_bucket(bucket, rng)
            attempts += 1
            
            if pair:
                p_sorted = tuple(sorted(pair))
                if p_sorted not in seen:
                    seen.add(p_sorted)
                    out.append({"id1": p_sorted[0], "id2": p_sorted[1], "label": 0, "neg_source": f})
                    remaining_quota[f] -= 1
                    made_progress = True
            
            if len(out) >= single_budget: break

    if multi_budget > 0 and len(out) < target_count:
        candidate_combos = [
            ("brand", "year"), ("brand", "model_norm_tokens"), 
            ("brand", "year", "model_norm_tokens")
        ]
        combos = [c for c in candidate_combos if all(k in df.columns for k in c)]
        rng.shuffle(combos)
        
        for combo in combos:
            if len(out) >= target_count: break
            
            buckets = defaultdict(list)
            cols = ["id", "vin"] + list(combo)
            sub = df[cols].dropna(subset=list(combo))
            for row in sub.itertuples(index=False):
                rid, vin = str(row[0]), str(row[1])
                key = tuple(row[2:])
                buckets[key].append((rid, vin))
            
            elig_keys = [k for k, v in buckets.items() if _eligible_bucket(v)]
            if not elig_keys: continue
            
            combo_name = "+".join(combo)
            need = target_count - len(out)
            want = min(need, max(1, multi_budget // max(1, len(combos))))
            
            made_here = 0
            for _ in range(want * 10):
                k = rng.choice(elig_keys)
                pair = _sample_pair_from_bucket(buckets[k], rng)
                attempts += 1
                if pair:
                    p_sorted = tuple(sorted(pair))
                    if p_sorted not in seen:
                        seen.add(p_sorted)
                        out.append({"id1": p_sorted[0], "id2": p_sorted[1], "label": 0, "neg_source": f"multi:{combo_name}"})
                        made_here += 1
                if made_here >= want: break

    if len(out) < target_count and available_fields:
        deficit = target_count - len(out)
        w = [max(1, len(eligible_vals_by_field.get(f, []))) for f in available_fields]
        for _ in range(deficit * 20):
            if len(out) >= target_count: break
            f = rng.choices(available_fields, weights=w, k=1)[0]
            vals = eligible_vals_by_field.get(f, [])
            if not vals: continue
            val = rng.choice(vals)
            pair = _sample_pair_from_bucket(buckets_by_field[f][val], rng)
            attempts += 1
            if pair:
                p_sorted = tuple(sorted(pair))
                if p_sorted not in seen:
                    seen.add(p_sorted)
                    out.append({"id1": p_sorted[0], "id2": p_sorted[1], "label": 0, "neg_source": f})

    single_counts = Counter()
    multi_counts = Counter()
    for p in out:
        src = p.get("neg_source", "")
        if "multi:" in src: multi_counts[src.replace("multi:", "")] += 1
        else: single_counts[src] += 1

    return out, dict(single_counts), dict(multi_counts)

def reconstruct_record_pool(pairs_df: pd.DataFrame) -> pd.DataFrame:
    left_cols = [c for c in pairs_df.columns if c.startswith("left_")]
    right_cols = [c for c in pairs_df.columns if c.startswith("right_")]
    
    rename_left = {c: c.replace("left_", "") for c in left_cols}
    rename_right = {c: c.replace("right_", "") for c in right_cols}
    
    df_left = pairs_df[["id1"] + left_cols].rename(columns={"id1": "id", **rename_left})
    df_right = pairs_df[["id2"] + right_cols].rename(columns={"id2": "id", **rename_right})
    
    pool = pd.concat([df_left, df_right], ignore_index=True)
    pool.drop_duplicates(subset="id", inplace=True)
    return pool

def generate_markdown_report(stats: List[Dict], out_path: Path):
    print(f"Generating statistics report at {out_path}...")
    lines = ["# Dataset Split Statistics", ""]
    
    lines.append("## General Overview")
    lines.append("| Split | Total Pairs | Positive (1) | Negative (0) | Pos % | Neg % |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    
    for s in stats:
        pct_p = (s['pos'] / s['total'] * 100) if s['total'] > 0 else 0
        pct_n = (s['neg'] / s['total'] * 100) if s['total'] > 0 else 0
        lines.append(f"| {s['name'].upper()} | {s['total']:,} | {s['pos']:,} | {s['neg']:,} | {pct_p:.2f}% | {pct_n:.2f}% |")
    
    lines.append("")
    
    lines.append("## Stratum Distribution")
    all_strata = set()
    for s in stats:
        all_strata.update(s['strata'].keys())
    sorted_strata = sorted(list(all_strata))
    
    header = "| Split | " + " | ".join([str(k) for k in sorted_strata]) + " |"
    sep = "| :--- | " + " | ".join(["---:" for _ in sorted_strata]) + " |"
    lines.append(header)
    lines.append(sep)
    
    for s in stats:
        row = f"| {s['name'].upper()} |"
        for k in sorted_strata:
            count = s['strata'].get(k, 0)
            row += f" {count:,} |"
        lines.append(row)
        
    lines.append("")
    lines.append("> **Note:** 'negative_mining' indicates sophisticated hard-negatives generated during splitting.")
    
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def main():
    in_path = Path(INPUT_PATH)
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_SEED)

    print(f"Loading positive pairs from {in_path}...")
    df_input = pd.read_csv(in_path, low_memory=False)
    
    df_input["id1"] = df_input["id1"].astype(str)
    df_input["id2"] = df_input["id2"].astype(str)

    df_input_pos_only = df_input[df_input["label"] == 1].copy()
    
    print(f"True Positives used for generation: {len(df_input_pos_only)}")
    
    vin_map = df_input_pos_only[["left_vin", "stratum"]].rename(columns={"left_vin": "vin"}).drop_duplicates(subset="vin")
    if vin_map["stratum"].isnull().any():
        vin_map["stratum"].fillna("unknown", inplace=True)

    print("Performing VIN-level splitting...")
    train_full_vins, test_vins = train_test_split(
        vin_map["vin"], test_size=0.10, stratify=vin_map["stratum"], random_state=RANDOM_SEED
    )
    
    mask_full = vin_map["vin"].isin(train_full_vins)
    labels_full = vin_map[mask_full]["stratum"]
    
    train_vins, val_vins = train_test_split(
        train_full_vins, test_size=0.11, stratify=labels_full, random_state=RANDOM_SEED
    )
    
    splits = {
        "train": set(train_vins),
        "val": set(val_vins),
        "test": set(test_vins)
    }

    stats_collector = []

    for split_name, vin_set in splits.items():
        print(f"\nProcessing {split_name.upper()}...")
        
        split_pos_df = df_input_pos_only[df_input_pos_only["left_vin"].isin(vin_set)].copy()
        n_pos = len(split_pos_df)
        
        if n_pos == 0:
            print("   Skipping (empty).")
            continue

        record_pool = reconstruct_record_pool(split_pos_df)
        
        neg_pairs_list, _, _ = generate_sophisticated_negatives(record_pool, n_pos, rng)
        
        if neg_pairs_list:
            neg_df = pd.DataFrame(neg_pairs_list)
            neg_df = neg_df.merge(record_pool.add_prefix("left_"), left_on="id1", right_on="left_id", how="left")
            neg_df = neg_df.merge(record_pool.add_prefix("right_"), left_on="id2", right_on="right_id", how="left")
            neg_df.drop(columns=["left_id", "right_id"], inplace=True)
            neg_df["stratum"] = "negative_mining"
            final_df = pd.concat([split_pos_df, neg_df], axis=0, ignore_index=True)
        else:
            final_df = split_pos_df

        final_df = final_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        
        final_df.drop(columns=["left_vin", "right_vin"], inplace=True, errors="ignore")
        
        out_file = outdir / f"{split_name}.csv"
        final_df.to_csv(out_file, index=False)
        
        n_p = (final_df["label"] == 1).sum()
        n_n = (final_df["label"] == 0).sum()
        stratum_counts = final_df["stratum"].value_counts().to_dict()
        
        stats_collector.append({
            "name": split_name,
            "total": len(final_df),
            "pos": n_p,
            "neg": n_n,
            "strata": stratum_counts
        })
        
        print(f"   Saved {out_file}: {len(final_df)} pairs ({n_p} pos / {n_n} neg)")

    generate_markdown_report(stats_collector, outdir / "stats.md")
    print("\nDone.")

if __name__ == "__main__":
    main()