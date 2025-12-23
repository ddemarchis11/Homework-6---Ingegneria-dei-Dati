import json
import random
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

INPUT_CSV = "datasets_cleaned/mediated/mediated_dataset.csv"
HARD_MEDIUM_JSON = "datasets_cleaned/stratification/hard_medium_todo.json"
OUT_HARD = "ground_truth/label_studio/labelstudio_hard.json"
OUT_MEDIUM = "ground_truth/label_studio/labelstudio_medium.json"

COMPARE_FIELDS = [
    "brand", "model_norm_full", "year", "price", "mileage", "color",
    "transmission", "drive_type", "vehicle_type", "description", "fuel",
    "engine_spec", "latitude", "longitude", "is_new", "salvage", "listing_date"
]

SEED = 42

MAX_PAIRS_PER_VIN_HARD = 0  
MAX_PAIRS_PER_VIN_MEDIUM = 50

TARGET_HARD_TOTAL = 20
TARGET_MEDIUM_TOTAL = 200

def norm_id(x: Any) -> str:
    if x is None:
        return ""
    try:
        if isinstance(x, float):
            if pd.isna(x):
                return ""
            if x.is_integer():
                return str(int(x))
            return str(x)
        if isinstance(x, int):
            return str(x)
        s = str(x).strip()
        if s.lower() in ("", "none", "nan"):
            return ""
        if s.endswith(".0"):
            base = s[:-2]
            if base.isdigit():
                return base
        return s
    except Exception:
        return str(x)

def sanitize_nans_to_none(obj: Any) -> Any:
    if isinstance(obj, float) and pd.isna(obj):
        return None
    if isinstance(obj, dict):
        return {k: sanitize_nans_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_nans_to_none(v) for v in obj]
    return obj

def load_hard_medium_groups(path: str) -> Dict[str, Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if "groups_by_vin" in data and isinstance(data["groups_by_vin"], dict):
        data = data["groups_by_vin"]

    if not isinstance(data, dict):
        raise ValueError("Formato inatteso nel JSON.")
    
    return data

def split_hard_medium(groups: Dict[str, Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    hard_vins: List[str] = []
    medium_vins: List[str] = []

    for vin, g in groups.items():
        m = (g or {}).get("metrics", {}) or {}
        match_pct = m.get("match_pct", None)

        if match_pct is None:
            hard_vins.append(str(vin))
            continue

        try:
            mp = float(match_pct)
            if mp < 0.50:
                hard_vins.append(str(vin))
            else:
                medium_vins.append(str(vin))
        except Exception:
            hard_vins.append(str(vin))

    return hard_vins, medium_vins

def vin_ids_from_group(groups: Dict[str, Dict[str, Any]], vin: str) -> List[str]:
    g = groups.get(vin, {}) or {}
    records = g.get("records", []) or []
    ids: List[str] = []
    for r in records:
        if isinstance(r, dict):
            nid = norm_id(r.get("id"))
            if nid:
                ids.append(nid)
    return list(dict.fromkeys(ids))

def export_for_label_studio(
    df: pd.DataFrame,
    pairs: List[Dict[str, Any]],
    compare_fields: List[str],
) -> List[Dict[str, Any]]:
    if "id" not in df.columns:
        return []

    df = df.copy()
    df["id"] = df["id"].map(norm_id)
    df["vin"] = df["vin"].astype("string")
    
    existing_fields = [c for c in compare_fields if c in df.columns]
    subset = df.set_index("id")[existing_fields + ["vin"]]
    subset = subset.astype(object).where(pd.notnull(subset), None)
    
    records_map = subset.to_dict(orient="index")
    tasks: List[Dict[str, Any]] = []

    for p in pairs:
        id1, id2 = norm_id(p["id1"]), norm_id(p["id2"])
        
        r1 = records_map.get(id1)
        r2 = records_map.get(id2)

        if not r1 or not r2:
            continue

        task_data: Dict[str, Any] = {
            "pair_id": f"{id1}-{id2}",
            "id_1": id1,
            "id_2": id2,
            "real_vin_1": str(r1.get("vin")),
            "real_vin_2": str(r2.get("vin")),
            "difficulty": p.get("difficulty"),
            "vin_group": p.get("vin"),
            "match_pct": p.get("match_pct"),
        }

        for f in existing_fields:
            task_data[f"{f}_1"] = r1.get(f)
            task_data[f"{f}_2"] = r2.get(f)

        tasks.append({"data": task_data})

    return tasks

def build_intra_vin_pairs(
    groups: Dict[str, Dict[str, Any]],
    vins: List[str],
    difficulty: str,
    max_pairs_per_vin: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    all_pairs: List[Dict[str, Any]] = []

    for vin in vins:
        g = groups.get(vin, {}) or {}
        metrics = g.get("metrics", {}) or {}
        match_pct = metrics.get("match_pct", None)

        ids = vin_ids_from_group(groups, vin)
        if len(ids) < 2:
            continue

        vin_pairs = [
            {"id1": a, "id2": b, "vin": vin, "difficulty": difficulty, "match_pct": match_pct}
            for a, b in combinations(ids, 2)
        ]

        if max_pairs_per_vin is not None and len(vin_pairs) > max_pairs_per_vin:
            rng.shuffle(vin_pairs)
            vin_pairs = vin_pairs[:max_pairs_per_vin]

        all_pairs.extend(vin_pairs)

    return all_pairs

def sample_exact_pairs(pairs: List[Dict[str, Any]], target: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    return shuffled[:target]

def main():
    df = pd.read_csv(INPUT_CSV, low_memory=False)

    if "id" not in df.columns or "vin" not in df.columns:
        raise ValueError("CSV columns error.")

    groups = load_hard_medium_groups(HARD_MEDIUM_JSON)
    hard_vins, medium_vins = split_hard_medium(groups)

    max_hard = None if (MAX_PAIRS_PER_VIN_HARD is None or MAX_PAIRS_PER_VIN_HARD <= 0) else MAX_PAIRS_PER_VIN_HARD
    max_med = None if (MAX_PAIRS_PER_VIN_MEDIUM is None or MAX_PAIRS_PER_VIN_MEDIUM <= 0) else MAX_PAIRS_PER_VIN_MEDIUM

    print("Generazione candidati HARD...")
    all_hard_candidates = build_intra_vin_pairs(groups, hard_vins, "hard", max_pairs_per_vin=max_hard, seed=SEED)
    
    print("Generazione candidati MEDIUM...")
    all_medium_candidates = build_intra_vin_pairs(groups, medium_vins, "medium", max_pairs_per_vin=max_med, seed=SEED)

    final_hard_pairs = sample_exact_pairs(all_hard_candidates, TARGET_HARD_TOTAL, seed=SEED)
    final_medium_pairs = sample_exact_pairs(all_medium_candidates, TARGET_MEDIUM_TOTAL, seed=SEED + 1)

    hard_tasks = export_for_label_studio(df, final_hard_pairs, COMPARE_FIELDS)
    medium_tasks = export_for_label_studio(df, final_medium_pairs, COMPARE_FIELDS)

    hard_tasks = sanitize_nans_to_none(hard_tasks)
    medium_tasks = sanitize_nans_to_none(medium_tasks)

    with open(OUT_HARD, "w", encoding="utf-8") as f:
        json.dump(hard_tasks, f, ensure_ascii=False, indent=2)

    with open(OUT_MEDIUM, "w", encoding="utf-8") as f:
        json.dump(medium_tasks, f, ensure_ascii=False, indent=2)

    print(f"HARD tasks generati: {len(hard_tasks)} (Target: {TARGET_HARD_TOTAL}, Disponibili: {len(all_hard_candidates)})")
    print(f"MEDIUM tasks generati: {len(medium_tasks)} (Target: {TARGET_MEDIUM_TOTAL}, Disponibili: {len(all_medium_candidates)})")

if __name__ == "__main__":
    main()