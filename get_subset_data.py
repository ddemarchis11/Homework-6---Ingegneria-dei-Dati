import csv
import os
import argparse
from pathlib import Path

def save_first_n_rows(input_csv: str, output_csv: str, n: int = 5, encoding: str = "utf-8"):
    input_path = Path(input_csv)
    output_path = Path(output_csv)

    if not input_path.exists():
        print(f"Errore: Il file {input_path} non è stato trovato.")
        return

    print(f"Elaborazione: {input_path.name} -> {output_path.name} ({n} righe)...")

    try:
        with input_path.open("r", newline="", encoding=encoding) as fin, \
             output_path.open("w", newline="", encoding=encoding) as fout:

            reader = csv.reader(fin)
            writer = csv.writer(fout)

            for i, row in enumerate(reader):
                if i >= n:
                    break
                writer.writerow(row)
        print("Fatto.")
        
    except Exception as e:
        print(f"Si è verificato un errore durante l'elaborazione: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estrae le prime N righe da file CSV.")
    parser.add_argument(
        "--size", 
        type=int, 
        default=1000, 
        help="Numero di righe da estrarre (default: 1000)"
    )
    args = parser.parse_args()

    out_dir = "datasets/subset"
    os.makedirs(out_dir, exist_ok=True)

    input_file_1 = "datasets/craigslist-carstrucks-data/vehicles.csv"
    output_file_1 = os.path.join(out_dir, f"craiglist_{args.size}_rows.csv")

    input_file_2 = "datasets/us-used-cars-dataset/used_cars_data.csv"
    output_file_2 = os.path.join(out_dir, f"used_cars_{args.size}_rows.csv")

    save_first_n_rows(input_file_1, output_file_1, n=args.size)
    save_first_n_rows(input_file_2, output_file_2, n=args.size)