from __future__ import annotations

import json
import pandas as pd
from pathlib import Path
from dataclasses import replace
from datasets.vin_config import CONFIGS, DatasetConfig

OUTPUT_DIR = Path("datasets_cleaned/intermediate")

def load_drop_ids(json_path: Path) -> set[str]:
    drop_ids: set[str] = set()
    if not json_path.exists():
        print(f"   [WARN] Drop file non trovato: {json_path}")
        return drop_ids

    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                drop_ids.add(str(rec["id"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

    return drop_ids


def load_modify_map(json_path: Path) -> dict[str, str]:
    modify_map: dict[str, str] = {}
    if not json_path.exists():
        print(f"   [WARN] Repaired file non trovato: {json_path}")
        return modify_map

    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                cid = str(rec["id"])

                new_vin = rec.get("vin") or rec.get("corrected_vin")
                if isinstance(new_vin, str):
                    new_vin = new_vin.strip()

                if new_vin:
                    modify_map[cid] = new_vin
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

    return modify_map


def clean_and_patch_dataset(cfg: DatasetConfig) -> None:
    vin_col = cfg.csv_vin_col
    id_col = cfg.csv_id_col

    print(f"\n{'='*60}")
    print(f"PATCH DATASET: {cfg.name.upper()}")
    print(f"{'='*60}")

    print("1. Caricamento JSONL (drop + repaired)...")
    ids_to_drop = load_drop_ids(cfg.out_drop)
    modifications = load_modify_map(cfg.out_repaired)

    print(f"   -> Drop IDs:      {len(ids_to_drop):,}")
    print(f"   -> Modifiche VIN: {len(modifications):,}")

    print(f"2. Lettura CSV: {cfg.raw_csv} ...")
    if not cfg.raw_csv.exists():
        print(f"   [ERROR] CSV non trovato: {cfg.raw_csv}")
        return

    df = pd.read_csv(cfg.raw_csv, low_memory=False)
    initial_len = len(df)
    print(f"   -> Righe iniziali: {initial_len:,}")

    if vin_col not in df.columns:
        print(f"   [ERROR] Colonna VIN '{vin_col}' non trovata.")
        print(f"          Colonne disponibili: {list(df.columns)}")
        return

    if id_col and id_col in df.columns:
        df["_match_id"] = df[id_col].astype(str)
    else:
        if id_col:
            print(f"   [WARN] Colonna ID '{id_col}' non trovata. Uso index come ID.")
        else:
            print("   [INFO] cfg.csv_id_col non impostato. Uso index come ID.")
        df["_match_id"] = df.index.astype(str)

    print(f"3. Drop VIN NaN su '{vin_col}'...")
    before = len(df)
    df = df.dropna(subset=[vin_col]).copy()
    print(f"   -> Rimossi: {before - len(df):,}")

    print("4. Drop record presenti nel file dropped...")
    before = len(df)
    if ids_to_drop:
        df = df[~df["_match_id"].isin(ids_to_drop)].copy()
    print(f"   -> Rimossi: {before - len(df):,}")

    print("5. Applico le correzioni VIN (repaired)...")
    before_nonnull = df[vin_col].notna().sum()

    if modifications:
        mask = df["_match_id"].isin(modifications.keys())
        n = int(mask.sum())
        if n:
            df.loc[mask, vin_col] = df.loc[mask, "_match_id"].map(modifications)
            print(f"   -> VIN aggiornati: {n:,}")
        else:
            print("   -> Nessun match ID trovato nel CSV per le modifiche.")
    else:
        print("   -> Nessuna modifica disponibile.")

    after_nonnull = df[vin_col].notna().sum()
    if after_nonnull != before_nonnull:
        print("   [WARN] Numero VIN non-null è cambiato dopo le modifiche (strano). Controlla i JSONL.")

    df.drop(columns=["_match_id"], inplace=True, errors="ignore")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_DIR / f"{cfg.name}_cleaned.csv"

    print(f"6. Salvo CSV pulito: {out_csv}")
    df.to_csv(out_csv, index=False)

    final_len = len(df)
    print(f"\n--- RIEPILOGO {cfg.name.upper()} ---")
    print(f"Iniziali: {initial_len:,}")
    print(f"Finali:   {final_len:,}")
    print(f"Delta:    {final_len - initial_len:,}")

if __name__ == "__main__":
    CONFIGS["craigslist"] = replace(
        CONFIGS["craigslist"],
        raw_csv=Path("datasets/craigslist-carstrucks-data/vehicles.csv"),
        json_dir=Path("datasets/vin_json/craigslist"),
    )
    CONFIGS["us_used_cars"] = replace(
        CONFIGS["us_used_cars"],
        raw_csv=Path("datasets/us-used-cars-dataset/used_cars_data.csv"),
        json_dir=Path("datasets/vin_json/us_used_cars"),
    )

    for cfg in CONFIGS.values():
        clean_and_patch_dataset(cfg)

