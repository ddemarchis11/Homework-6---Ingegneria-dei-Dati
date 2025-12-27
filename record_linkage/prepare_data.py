from pathlib import Path
import pandas as pd
import sys

SCRIPT_DIR = Path(__file__).resolve().parent

BASE_INPUT_A = SCRIPT_DIR.parent / "ground_truth" / "blocked_labeled_set"
BASE_INPUT_B = SCRIPT_DIR.parent / "ground_truth" / "blocked_labeled_sets"
BASE_INPUT = BASE_INPUT_A if BASE_INPUT_A.exists() else BASE_INPUT_B

BASE_OUTPUT = Path("data")
STRATEGIES = ["brand_fuel_transmission_year", "brand_year"]
READ_KWARGS = dict()

def build_entity_tables(df_pairs: pd.DataFrame):
    df_pairs = df_pairs.copy()
    df_pairs.columns = df_pairs.columns.str.strip()

    df_pairs["left_id"] = df_pairs["left_id"].astype(str)
    df_pairs["right_id"] = df_pairs["right_id"].astype(str)

    left_cols = [c for c in df_pairs.columns if c.startswith("left_") and c != "left_id"]
    right_cols = [c for c in df_pairs.columns if c.startswith("right_") and c != "right_id"]
    if not left_cols or not right_cols:
        raise ValueError("Colonne left_* o right_* mancanti (escludendo left_id/right_id).")

    df_left = df_pairs[["left_id"] + left_cols].drop_duplicates("left_id").copy()
    df_left = df_left.rename(columns={c: c.replace("left_", "", 1) for c in left_cols})
    df_left = df_left.set_index("left_id")

    df_right = df_pairs[["right_id"] + right_cols].drop_duplicates("right_id").copy()
    df_right = df_right.rename(columns={c: c.replace("right_", "", 1) for c in right_cols})
    df_right = df_right.set_index("right_id")

    cols_to_remove = ["vin", "model", "model_norm_tokens"]
    
    df_left = df_left.drop(columns=cols_to_remove, errors="ignore")
    df_right = df_right.drop(columns=cols_to_remove, errors="ignore")

    return df_pairs, df_left, df_right

def build_pairs(df_pairs: pd.DataFrame):
    cand = df_pairs[["left_id", "right_id"]].drop_duplicates().reset_index(drop=True)
    pairs_with_label = df_pairs[["left_id", "right_id", "label"]].drop_duplicates().reset_index(drop=True)
    return cand, pairs_with_label

def transform_one_split(csv_path: Path, out_dir: Path):
    df_pairs = pd.read_csv(csv_path, encoding="utf-8-sig", **READ_KWARGS)

    needed = {"left_id", "right_id", "label"}
    missing = needed - set(df_pairs.columns)
    if missing:
        raise ValueError(f"{csv_path} manca colonne: {sorted(missing)}")

    df_pairs, df_left, df_right = build_entity_tables(df_pairs)
    cand, pairs_with_label = build_pairs(df_pairs)

    out_dir.mkdir(parents=True, exist_ok=True)

    df_left.to_csv(out_dir / "left_table.csv", index=True)
    df_right.to_csv(out_dir / "right_table.csv", index=True)
    cand.to_csv(out_dir / "candidate_pairs.csv", index=False)
    pairs_with_label.to_csv(out_dir / "pairs_with_label.csv", index=False)

    print(f"[OK] {csv_path} -> {out_dir}")
    print(f"     left={len(df_left):,} right={len(df_right):,} cand={len(cand):,} labeled_pairs={len(pairs_with_label):,}")

def main():
    if not BASE_INPUT.exists():
        print(f"[ERROR] Input base dir not found: {BASE_INPUT_A} or {BASE_INPUT_B}", file=sys.stderr)
        sys.exit(1)

    BASE_OUTPUT.mkdir(parents=True, exist_ok=True)

    for strat in STRATEGIES:
        strat_in = BASE_INPUT / strat
        if not strat_in.exists():
            print(f"[WARN] Strategy dir not found, skipping: {strat_in}")
            continue

        csvs = sorted(strat_in.glob("*.csv"))
        if not csvs:
            print(f"[WARN] No CSV found in: {strat_in}")
            continue

        for csv_path in csvs:
            name = csv_path.stem.lower()
            if "train" in name:
                split = "train"
            elif "val" in name or "valid" in name:
                split = "val"
            elif "test" in name:
                split = "test"
            else:
                split = csv_path.stem

            strat_out = BASE_OUTPUT / strat / split
            transform_one_split(csv_path, strat_out)

    print("[DONE]")

if __name__ == "__main__":
    main()