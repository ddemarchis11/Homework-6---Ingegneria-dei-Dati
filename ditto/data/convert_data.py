import pandas as pd
from pathlib import Path

MEDIATED_FIELDS = [
    "brand", "year", "model_norm_full", "mileage", "price", "color",
    "transmission", "drive_type", "vehicle_type", "fuel", "engine_spec",
    "latitude", "longitude", "is_new", "salvage", "listing_date_days",
]

def serialize(row, prefix):
    parts = []
    for f in MEDIATED_FIELDS:
        val = str(row.get(f"{prefix}_{f}", "")).strip()
        if val and val != "nan":
            parts.append(f"COL {f} VAL {val}")
    return " ".join(parts)

def convert_folder(in_dir: Path, out_dir: Path):
    
    files_map = {
        "train.csv": "train.txt",
        "val.csv": "val.txt", 
        "test.csv":  "test.txt"
    }

    for csv_name, txt_name in files_map.items():
        in_file = in_dir / csv_name
        if not in_file.exists(): 
            continue
            
        print(f"  -> Converto {csv_name}...")
        df = pd.read_csv(in_file, dtype=str)
        
        with open(out_dir / txt_name, "w", encoding="utf-8") as f:
            for _, row in df.iterrows():
                left = serialize(row, "left")
                right = serialize(row, "right")
                f.write(f"{left}\t{right}\t{row['label']}\n")

if __name__ == "__main__":
    SCRIPT_DIR = Path(__file__).resolve().parent
    ROOT_IN = SCRIPT_DIR.parent.parent / "ground_truth" / "blocked_labeled_sets"
    
    if not ROOT_IN.exists():
        print(f"Errore: Cartella input non trovata: {ROOT_IN}")
        exit()

    for strategy_dir in ROOT_IN.iterdir():
        if strategy_dir.is_dir():
            print(f"Processando strategia: {strategy_dir.name}")
            convert_folder(strategy_dir, Path(strategy_dir.name))
            
    print("Fatto.")