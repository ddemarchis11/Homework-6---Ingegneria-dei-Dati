import argparse
import json
import random
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

RANDOM_SEED = 42

def process_only_positives(input_path: Path, output_dir: Path):
    print(f"Loading input from {input_path}...")
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    groups = data.get("groups_by_vin", {})
    all_records = []
    
    print("Extracting records and generating ONLY positive pairs...")
    positive_pairs = []
    
    for vin, group_data in groups.items():
        records = group_data.get("records", [])
        if not records:
            continue
            
        all_records.extend(records)
        ids = [r["id"] for r in records]
        
        if len(ids) < 2:
            continue
            
        for id1, id2 in combinations(ids, 2):
            p = {"id1": min(id1, id2), "id2": max(id1, id2), "label": 1}
            positive_pairs.append(p)

    print(f"Total records found: {len(all_records)}")
    print(f"Total positive pairs generated: {len(positive_pairs)}")

    if not positive_pairs:
        print("No positive pairs found. Exiting.")
        return

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(positive_pairs)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "pairs_hard_medium.json"
    
    output_json = {
        "stratum": "positives_only",
        "n_vins": len(groups),
        "n_records": len(all_records),
        "pos": len(positive_pairs),
        "pairs": positive_pairs
    }

    print(f"Saving output to {out_file}...")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(output_json, f, ensure_ascii=False, indent=2)

def generate_final_csv(json_dir: Path, source_csv_path: Path, output_csv_path: Path):
    print("\n--- Generating Final CSV ---")
    
    if not source_csv_path.exists():
        print(f"Error: Source CSV not found at {source_csv_path}")
        return

    print(f"Loading source data from {source_csv_path}...")
    df_src = pd.read_csv(source_csv_path, low_memory=False)
    df_src["id"] = df_src["id"].astype(str)

    all_pairs_data = []
    json_files = list(json_dir.glob("*.json"))
    
    print(f"Found {len(json_files)} JSON files in {json_dir}. Merging pairs...")
    
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                content = json.load(f)
                
            pairs = content.get("pairs", []) if isinstance(content, dict) else content
            stratum = content.get("stratum", jf.stem) if isinstance(content, dict) else jf.stem
            
            for p in pairs:
                p_clean = {
                    "id1": str(p["id1"]),
                    "id2": str(p["id2"]),
                    "label": p["label"],
                    "stratum": stratum
                }
                all_pairs_data.append(p_clean)
                
        except Exception as e:
            print(f"Skipping {jf}: {e}")

    if not all_pairs_data:
        print("No pairs found.")
        return

    df_pairs = pd.DataFrame(all_pairs_data)
    print(f"Total pairs to hydrate: {len(df_pairs)}")

    print("Hydrating left records...")
    df_final = df_pairs.merge(
        df_src.add_prefix("left_"), 
        left_on="id1", 
        right_on="left_id", 
        how="left"
    )

    print("Hydrating right records...")
    df_final = df_final.merge(
        df_src.add_prefix("right_"), 
        left_on="id2", 
        right_on="right_id", 
        how="left"
    )

    df_final.drop(columns=["left_id", "right_id"], inplace=True, errors="ignore")

    print(f"Saving fully hydrated dataset to {output_csv_path}...")
    df_final.to_csv(output_csv_path, index=False)
    print("Final CSV generation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="datasets_cleaned/stratification/hard_medium_todo.json")
    parser.add_argument("--outdir", type=str, default="ground_truth/data")
    parser.add_argument("--source_csv", type=str, default="datasets_cleaned/mediated/mediated_dataset.csv")
    args = parser.parse_args()
    
    process_only_positives(Path(args.input), Path(args.outdir))
    
    final_csv_name = Path(args.outdir) / "final_pairs_positives.csv"
    generate_final_csv(Path(args.outdir), Path(args.source_csv), final_csv_name)