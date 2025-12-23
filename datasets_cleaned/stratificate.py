import argparse
import json
import random
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List

try:
    from rapidfuzz import fuzz
except ImportError:
    from fuzzywuzzy import fuzz


FUZZY_PRICE_TOLERANCE = 0.05
FUZZY_MILEAGE_TOLERANCE = 0.05
FUZZY_GEO_TOLERANCE = 0.002
FUZZY_DESC_JACCARD_TOLERANCE = 0.8

RANDOM_SEED = 42
MAX_POS_PAIRS_PER_VIN = 10  

THRESHOLD_MEDIUM = 0.50
THRESHOLD_EASY = 0.80
THRESHOLD_VERY_EASY = 0.90

DEFAULT_COMPARE_FIELDS = [
    "brand", "year", "model_norm_tokens", "mileage", "price", "color",
    "transmission", "drive_type", "vehicle_type", "fuel", "engine_spec",
    "latitude", "longitude", "is_new", "salvage", "description"
]

@dataclass(frozen=True)
class VinMetrics:
    vin: str
    n_records: int
    n_comparable_fields: int
    match_fields: int
    match_pct: float


def ensure_id_column(df: pd.DataFrame) -> pd.DataFrame:
    if "id" in df.columns:
        return df
    df = df.copy()
    df["id"] = range(len(df))
    return df

def compute_jaccard_similarity(s1: Any, s2: Any) -> float:
    set1 = set(s1) if isinstance(s1, (list, set)) else set(str(s1).split())
    set2 = set(s2) if isinstance(s2, (list, set)) else set(str(s2).split())
    if not set1 or not set2: return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0

def get_compare_fields(df: pd.DataFrame, requested: List[str]) -> List[str]:
    if "vin" not in df.columns:
        raise ValueError("Missing required column: vin")
    fields = [c for c in requested if c in df.columns]
    if not fields:
        raise ValueError("No comparison fields found in dataset.")
    return fields

def preprocess_series_for_compare(series: pd.Series, field: str) -> pd.Series:
    if series.dtype == "object" or series.dtype.name == "string":
        s = series.astype(str).str.lower().str.strip()
        return s.replace({"nan": None, "": None, "none": None})

    if field == "year":
        y = pd.to_numeric(series, errors="coerce")
        return y.mask((y < 1900) | (y > 2026))

    if field == "price":
        v = pd.to_numeric(series, errors="coerce")
        return v.mask(v < 100)

    if field == "mileage":
        v = pd.to_numeric(series, errors="coerce")
        return v.mask(v < 0)

    return series

def is_strings_close(s1: str, s2: str) -> bool:
    if s1 == s2: return True
    score = fuzz.ratio(s1, s2)
    if len(s1) < 5 or len(s2) < 5: return score >= 70
    return score >= 85

def is_match_fuzzy(series: pd.Series, field: str) -> bool:
    if series.nunique() == 1: return True
    
    if field in ["model_norm_tokens", "description"]: 
        uniq = series.unique()
        if len(uniq) > 5: return False
        for a, b in combinations(uniq, 2):
            sim = compute_jaccard_similarity(str(a), str(b))
            if sim < FUZZY_DESC_JACCARD_TOLERANCE: return False
        return True

    if field in {"price", "mileage"}:
        try:
            v = series.astype(float)
            v_min, v_max = v.min(), v.max()
            if v_max == 0: return True
            diff_pct = (v_max - v_min) / v_max
            thr = FUZZY_PRICE_TOLERANCE if field == "price" else FUZZY_MILEAGE_TOLERANCE
            return diff_pct <= thr
        except (ValueError, TypeError): return False

    if field in {"latitude", "longitude"}:
        try:
            v = series.astype(float)
            return (v.max() - v.min()) <= FUZZY_GEO_TOLERANCE
        except (ValueError, TypeError): return False

    if series.dtype == object or series.dtype.name == "string":
        uniq = series.unique()
        if len(uniq) > 5: return False
        for a, b in combinations(uniq, 2):
            if not is_strings_close(str(a), str(b)): return False
        return True

    return False

def compute_vin_metrics(group: pd.DataFrame, compare_fields: List[str]) -> VinMetrics:
    comparable_fields = 0
    match_fields = 0

    for f in compare_fields:
        clean_s = preprocess_series_for_compare(group[f], f).dropna()
        if len(clean_s) < 2: continue
        comparable_fields += 1
        if is_match_fuzzy(clean_s, f): match_fields += 1

    match_pct = (match_fields / comparable_fields) if comparable_fields else 0.0

    return VinMetrics(
        vin=str(group["vin"].iloc[0]),
        n_records=len(group),
        n_comparable_fields=comparable_fields,
        match_fields=match_fields,
        match_pct=match_pct,
    )

def assign_stratum(match_pct: float) -> str:
    if match_pct < THRESHOLD_MEDIUM: return "hard"
    if match_pct < THRESHOLD_EASY: return "medium"
    if match_pct < THRESHOLD_VERY_EASY: return "easy"
    return "very_easy"

def sample_balanced_vins(vins_by_stratum: Dict[str, List[str]], rng: random.Random) -> Dict[str, List[str]]:
    hard = list(vins_by_stratum.get("hard", []))
    medium = list(vins_by_stratum.get("medium", []))
    easy = list(vins_by_stratum.get("easy", []))
    very_easy = list(vins_by_stratum.get("very_easy", []))

    n_non_easy = len(hard) + len(medium)
    target_easy_total = max(n_non_easy, 100)
    n_easy_slot = target_easy_total // 2
    n_very_easy_slot = target_easy_total - n_easy_slot

    rng.shuffle(easy)
    rng.shuffle(very_easy)

    return {
        "hard": hard,
        "medium": medium,
        "easy": easy[: min(n_easy_slot, len(easy))],
        "very_easy": very_easy[: min(n_very_easy_slot, len(very_easy))],
    }

def build_positive_pairs_for_vins(
    df: pd.DataFrame,
    vins: List[str],
    rng: random.Random,
    max_pairs_per_vin: int
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    sub = df[df["vin"].isin(vins)]
    for _, g in sub.groupby("vin"):
        ids = g["id"].tolist()
        if len(ids) < 2: continue
        
        all_pairs = list(combinations(ids, 2))
        rng.shuffle(all_pairs)
        
        for a, b in all_pairs[:max_pairs_per_vin]:
            out.append({"id1": int(a), "id2": int(b), "label": 1})
    return out

def build_pairs_for_stratum_pos_only(
    df: pd.DataFrame,
    vins: List[str],
    compare_fields: List[str],
    rng: random.Random,
) -> Dict[str, Any]:

    df_s = df[df["vin"].isin(vins)].copy()
    
    pos = build_positive_pairs_for_vins(df_s, vins, rng, MAX_POS_PAIRS_PER_VIN)
    
    neg = [] 
    
    pairs = pos[:] 
    rng.shuffle(pairs)
    
    return {
        "pairs": pairs,
        "pos": len(pos),
        "neg_single_counts": {},
        "neg_multi_counts": {},
        "n_vins": len(vins),
        "n_records": int(len(df_s)),
    }

def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def main() -> None:
    global MAX_POS_PAIRS_PER_VIN

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="mediated/mediated_dataset.csv")
    parser.add_argument("--outdir", type=str, default="stratification")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--max_pos_per_vin", type=int, default=MAX_POS_PAIRS_PER_VIN)
    args = parser.parse_args()

    MAX_POS_PAIRS_PER_VIN = args.max_pos_per_vin
    rng = random.Random(args.seed)

    in_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path, low_memory=False)
    df = ensure_id_column(df)

    compare_fields = get_compare_fields(df, DEFAULT_COMPARE_FIELDS)

    vin_counts = df["vin"].value_counts(dropna=False)
    dup_vins = vin_counts[vin_counts >= 2].index.astype(str).tolist()

    df_dup = df[df["vin"].astype(str).isin(dup_vins)].copy()
    df_dup["vin"] = df_dup["vin"].astype(str)

    metrics: Dict[str, Dict[str, Any]] = {}
    vins_by_stratum: Dict[str, List[str]] = {"hard": [], "medium": [], "easy": [], "very_easy": []}
    score_values: List[float] = []

    for vin, g in df_dup.groupby("vin"):
        m = compute_vin_metrics(g, compare_fields)
        metrics[vin] = {
            "vin": m.vin,
            "n_records": m.n_records,
            "n_comparable_fields": m.n_comparable_fields,
            "match_fields": m.match_fields,
            "match_pct": round(m.match_pct, 4),
        }
        score_values.append(m.match_pct)
        vins_by_stratum[assign_stratum(m.match_pct)].append(vin)

    selected_vins = sample_balanced_vins(vins_by_stratum, rng)

    all_selected_vins = set(sum(selected_vins.values(), []))
    df_selected = df_dup[df_dup["vin"].isin(all_selected_vins)].copy()

    hard_medium_vins = selected_vins["hard"] + selected_vins["medium"]
    hm_groups = {}
    cols = ["id", "vin", "listing_date"] + compare_fields
    
    cols = [c for c in cols if c in df_selected.columns]

    for vin, g in df_selected[df_selected["vin"].isin(hard_medium_vins)].groupby("vin"):
        subset = g[cols].copy()
        subset = subset.astype(object).where(pd.notnull(subset), None)
        hm_groups[vin] = {
            "vin": vin,
            "metrics": metrics.get(vin, {}),
            "records": subset.to_dict(orient="records"),
        }

    write_json(
        outdir / "hard_medium_todo.json",
        {
            "thresholds": {
                "medium": THRESHOLD_MEDIUM,
                "easy": THRESHOLD_EASY,
                "very_easy": THRESHOLD_VERY_EASY,
            },
            "vins": {"hard": selected_vins["hard"], "medium": selected_vins["medium"]},
            "groups_by_vin": hm_groups,
        },
    )

    easy_result = build_pairs_for_stratum_pos_only(
        df_selected, selected_vins["easy"], compare_fields, random.Random(args.seed + 1)
    )
    very_easy_result = build_pairs_for_stratum_pos_only(
        df_selected, selected_vins["very_easy"], compare_fields, random.Random(args.seed + 2)
    )

    write_json(
        outdir / "pairs_easy.json",
        {
            "stratum": "easy",
            "compare_fields": compare_fields,
            "n_vins": easy_result["n_vins"],
            "n_records": easy_result["n_records"],
            "pos": easy_result["pos"],
            "pairs": easy_result["pairs"],
        },
    )
    write_json(
        outdir / "pairs_very_easy.json",
        {
            "stratum": "very_easy",
            "compare_fields": compare_fields,
            "n_vins": very_easy_result["n_vins"],
            "n_records": very_easy_result["n_records"],
            "pos": very_easy_result["pos"],
            "pairs": very_easy_result["pairs"],
        },
    )

    write_json(outdir / "vin_metrics.json", metrics)

    def fmt_int(x: int) -> str:
        return f"{x:,}"

    total_records = int(len(df))
    total_dup_records = int(len(df_dup))
    total_dup_vins = int(len(dup_vins))

    hard_n = len(selected_vins["hard"])
    medium_n = len(selected_vins["medium"])
    easy_n = len(selected_vins["easy"])
    very_easy_n = len(selected_vins["very_easy"])
    non_easy = hard_n + medium_n

    stats_lines = []
    stats_lines.append("# Stratification Stats (No Negatives Phase)\n")
    stats_lines.append(f"- Input: `{in_path.as_posix()}`")
    stats_lines.append(f"- Records totali: {fmt_int(total_records)}")
    stats_lines.append(f"- Records con VIN duplicato (>=2): {fmt_int(total_dup_records)}")
    stats_lines.append(f"- VIN duplicati: {fmt_int(total_dup_vins)}")
    stats_lines.append(
        f"- Thresholds: Medium>={THRESHOLD_MEDIUM}, Easy>={THRESHOLD_EASY}, V.Easy>={THRESHOLD_VERY_EASY}"
    )
    stats_lines.append("")

    stats_lines.append("## VIN per strato (prima del sampling)")
    stats_lines.append("| strato | VIN |")
    stats_lines.append("| :--- | ---: |")
    for s in ["hard", "medium", "easy", "very_easy"]:
        stats_lines.append(f"| {s} | {fmt_int(len(vins_by_stratum.get(s, [])))} |")
    stats_lines.append("")

    stats_lines.append("## Sampling bilanciato")
    stats_lines.append(f"- hard + medium tenuti tutti: **{fmt_int(non_easy)} VIN**")
    stats_lines.append(f"- easy + very_easy campionati: **{fmt_int(easy_n + very_easy_n)} VIN**")
    stats_lines.append("")

    stats_lines.append("## Distribuzione Match Score")
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    labels = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    hist, _ = np.histogram(score_values, bins=bins)

    stats_lines.append("| Match Pct | VIN Count |")
    stats_lines.append("| :---: | ---: |")
    for label, count in zip(labels, hist):
        stats_lines.append(f"| {label} | {fmt_int(int(count))} |")
    stats_lines.append("")

    stats_lines.append("## Coppie Positive Generate (Negativi delegati alla fase successiva)")
    stats_lines.append("| strato | pos | neg (placeholder) |")
    stats_lines.append("| :--- | ---: | ---: |")
    stats_lines.append(f"| easy | {fmt_int(easy_result['pos'])} | 0 |")
    stats_lines.append(f"| very_easy | {fmt_int(very_easy_result['pos'])} | 0 |")
    stats_lines.append("")

    stats_lines.append("## Output salvati")
    stats_lines.append("- `pairs_easy.json` (Solo positivi)")
    stats_lines.append("- `pairs_very_easy.json` (Solo positivi)")
    stats_lines.append("- `hard_medium_todo.json`")
    stats_lines.append("- `vin_metrics.json`")
    stats_lines.append("- `stats.md`")
    stats_lines.append("")

    (outdir / "stats.md").write_text("\n".join(stats_lines), encoding="utf-8")
    print(f"Statistics written to {outdir / 'stats.md'}")

if __name__ == "__main__":
    main()