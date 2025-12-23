import pandas as pd
import numpy as np
from pathlib import Path

DATASET_NAME = "mediated"
INPUT_PATH = Path("mediated_dataset.csv")
OUTPUT_DIR = Path("")
OUTPUT_STATS_FILE = OUTPUT_DIR / "statistics.md"

VIN_COL = "vin"

EXCLUDE_COMPARE_COLS = {
    "id",
    "source_dataset",
    "source_id",
    "vin",
    "description",
    "listing_date",
    "model",
    "model_norm_tokens"
}

PCT_BUCKETS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

def _markdown_table_from_series(s: pd.Series, col_name: str) -> str:
    rows = ["| Livello | " + col_name + " |", "| :---: | ---: |"]
    for k, v in s.items():
        rows.append(f"| {int(k)} | {int(v):,} |")
    return "\n".join(rows)

def _bucketize_pct(series_pct: pd.Series, buckets):
    bins = buckets
    labels = [f"{bins[i]}-{bins[i+1]}" for i in range(len(bins) - 1)]
    clipped = series_pct.clip(lower=bins[0], upper=bins[-1])
    return pd.cut(clipped, bins=bins, labels=labels, include_lowest=True, right=True)

def process_mediated():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH, low_memory=False)

    if VIN_COL not in df.columns:
        raise ValueError(f"Colonna VIN '{VIN_COL}' non trovata in {INPUT_PATH}")

    vin_series = df[VIN_COL].astype(str)
    valid_vin_mask = df[VIN_COL].notna() & (vin_series.str.strip() != "") & (vin_series.str.lower().str.strip() != "nan")
    df = df[valid_vin_mask].copy()

    vin_counts = df.groupby(VIN_COL).size()
    dup_vins = vin_counts[vin_counts > 1].index
    dup_vins_count = int(len(dup_vins))

    compare_cols = [c for c in df.columns if c not in EXCLUDE_COMPARE_COLS]
    if not compare_cols:
        raise ValueError("Nessuna colonna da confrontare.")
    n_fields = len(compare_cols)

    vin_metrics = pd.DataFrame(index=dup_vins)
    vin_metrics["match_field_count"] = 0
    vin_metrics["comparable_field_count"] = 0

    df_dup = df[df[VIN_COL].isin(dup_vins)][[VIN_COL] + compare_cols].copy()

    for col in compare_cols:
        tmp_nonnull = df_dup[[VIN_COL, col]].dropna(subset=[col])
        if tmp_nonnull.empty:
            continue

        nonnull_count = tmp_nonnull.groupby(VIN_COL).size()

        comparable_vins = nonnull_count.index[nonnull_count >= 2]
        if len(comparable_vins) > 0:
            vin_metrics.loc[comparable_vins, "comparable_field_count"] += 1

        vc = tmp_nonnull.groupby([VIN_COL, col]).size()
        nunique = vc.groupby(level=0).size()

        nn_aligned = nonnull_count.reindex(nunique.index).fillna(0).astype(int)

        match_mask = (nunique == 1) & (nn_aligned >= 2)
        if match_mask.any():
            vin_metrics.loc[nunique.index[match_mask], "match_field_count"] += 1

    dist_matches = vin_metrics["match_field_count"].value_counts().sort_index()

    denom = vin_metrics["comparable_field_count"]
    vin_metrics["match_pct"] = np.where(
        denom > 0,
        (vin_metrics["match_field_count"] / denom) * 100.0,
        0.0
    )

    bucket_matches = _bucketize_pct(vin_metrics["match_pct"], PCT_BUCKETS).value_counts().sort_index()

    with open(OUTPUT_STATS_FILE, "w", encoding="utf-8") as f:
        f.write(f"# Overlap Report (Real Matches): {DATASET_NAME}\n\n")
        f.write("## Definizione di Match\n")
        f.write("Un campo è considerato in **MATCH** per un VIN se:\n")
        f.write("1. I `NaN` vengono esclusi.\n")
        f.write("2. Rimangono **almeno 2 record** valorizzati.\n")
        f.write("3. Tutti i valori rimasti sono **identici**.\n\n")
        f.write("> Esempio: `['A', 'A', NaN]` -> **MATCH** (2 valori identici).\n")
        f.write("> Esempio: `['A', NaN, NaN]` -> **NO MATCH** (Non c'è sovrapposizione, solo un dato singolo).\n\n")

        f.write("## Dimensioni\n\n")
        f.write(f"- **VIN duplicati analizzati**: {dup_vins_count:,}\n")
        f.write(f"- **Campi totali analizzati**: {n_fields}\n\n")

        f.write("## Distribuzione Match (Frequenza Assoluta)\n")
        f.write("Quanti VIN hanno un match confermato su esattamente X campi?\n\n")
        f.write(_markdown_table_from_series(dist_matches, "Numero VIN"))
        f.write("\n\n")

        f.write("## Distribuzione Match (Percentuale)\n")
        f.write("Su quale percentuale dei **campi comparabili** (>=2 valori non-NaN per VIN) i VIN trovano un accordo (match)?\n\n")
        f.write("| % Campi in Match | Numero VIN |\n| :---: | ---: |\n")
        for k, v in bucket_matches.items():
            f.write(f"| {k} | {int(v):,} |\n")
        f.write("\n")

    print(f"[OK] Report salvato: {OUTPUT_STATS_FILE}")

if __name__ == "__main__":
    process_mediated()
