import pandas as pd
from pathlib import Path

INPUT_PATH = Path("craigslist_cleaned.csv")
OUTPUT_FILE = "craigslist_deduped.csv"

IMMUTABLE_COLS = ["year", "manufacturer", "model", "fuel", "cylinders", "transmission", "drive", "size"]
VIN_COL = "VIN"
DATE_COL = "posting_date"

def clean_craigslist():
    print(f"Caricamento dati da {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH, low_memory=False)

    if DATE_COL not in df.columns:
        raise ValueError(f"Colonna data '{DATE_COL}' mancante.")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], utc=True, errors='coerce')

    check_cols = [c for c in IMMUTABLE_COLS if c in df.columns]
    nunique_by_vin = df.groupby(VIN_COL)[check_cols].nunique(dropna=True)
    conflict_mask = nunique_by_vin.max(axis=1) > 1
    hard_vins = conflict_mask[conflict_mask].index

    df_hard = df[df[VIN_COL].isin(hard_vins)].copy()
    df_safe = df[~df[VIN_COL].isin(hard_vins)].copy()

    df_safe = df_safe.sort_values(by=[VIN_COL, DATE_COL], ascending=[True, False], na_position='last')
    df_safe_clean = df_safe.drop_duplicates(subset=[VIN_COL], keep='first')

    df_final = pd.concat([df_safe_clean, df_hard]).reset_index(drop=True)

    df_final.to_csv(OUTPUT_FILE, index=False)

    total_rows = len(df_final)
    total_unique_vins = df_final[VIN_COL].nunique()
    
    vin_counts = df_final[VIN_COL].value_counts()
    duplicate_vins = vin_counts[vin_counts > 1]
    num_duplicate_vins = len(duplicate_vins)
    rows_in_conflict = duplicate_vins.sum()

    print(f"\n--- Report Finale ---")
    print(f"File salvato in: {OUTPUT_FILE}")
    print(f"Righe totali nel nuovo dataset: {total_rows:,}")
    print(f"Totale VIN unici: {total_unique_vins:,}")
    print(f"-" * 30)
    print(f"VIN ancora duplicati (Conflitti Hard): {num_duplicate_vins:,}")
    print(f"Righe coinvolte in conflitti: {rows_in_conflict:,}")
    print(f"Righe pulite (1 VIN = 1 Riga): {total_rows - rows_in_conflict:,}")

if __name__ == "__main__":
    clean_craigslist()