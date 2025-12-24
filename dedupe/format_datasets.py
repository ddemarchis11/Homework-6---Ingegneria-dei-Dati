import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

MEDIATED_FIELDS = [
    "brand",
    "year",
    "model_norm_full",
    "mileage",
    "price",
    "color",
    "transmission",
    "drive_type",
    "vehicle_type",
    "fuel",
    "engine_spec",
    "latitude",
    "longitude",
    "is_new",
    "salvage",
    "listing_date_days",
]

NUM_INT_FIELDS = {"year", "listing_date_days"}
NUM_FLOAT_FIELDS = {"mileage", "price", "latitude", "longitude"}
BOOL_FIELDS = {"is_new", "salvage"}

LEFT_PREFIX = "left_"
RIGHT_PREFIX = "right_"


def _empty_to_none(s: Any) -> Optional[str]:
    if s is None:
        return None
    if isinstance(s, str):
        t = s.strip()
        return t if t != "" else None
    return str(s)


def _parse_bool(s: Optional[str]) -> Optional[bool]:
    if s is None:
        return None
    sl = s.strip().lower()
    if sl in {"true", "t", "1", "yes", "y", "si", "sì"}:
        return True
    if sl in {"false", "f", "0", "no", "n"}:
        return False
    return None


def _parse_int(s: Optional[str]) -> Optional[int]:
    if s is None:
        return None
    try:
        return int(float(s))
    except Exception:
        return None


def _parse_float(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    try:
        return float(s)
    except Exception:
        return None


def row_to_dedupe_record(row: Dict[str, str], prefix: str) -> Dict[str, Any]:
    rec: Dict[str, Any] = {}
    for f in MEDIATED_FIELDS:
        col = f"{prefix}{f}"
        v = _empty_to_none(row.get(col))

        if f in BOOL_FIELDS:
            rec[f] = _parse_bool(v)
        elif f in NUM_INT_FIELDS:
            rec[f] = _parse_int(v)
        elif f in NUM_FLOAT_FIELDS:
            rec[f] = _parse_float(v)
        else:
            rec[f] = v
    return rec


def build_dedupe_labeled_pairs(
    pairs_csv_path: str | Path,
    out_json_path: str | Path,
    *,
    label_col: str = "label",
    match_values: Set[str] = {"1", "match", "true", "yes"},
    distinct_values: Set[str] = {"0", "distinct", "false", "no"},
    limit_match: Optional[int] = None,
    limit_distinct: Optional[int] = None,
) -> Dict[str, List[List[Dict[str, Any]]]]:

    pairs_csv_path = Path(pairs_csv_path)
    out_json_path = Path(out_json_path)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)

    match_pairs: List[List[Dict[str, Any]]] = []
    distinct_pairs: List[List[Dict[str, Any]]] = []

    with pairs_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lab_raw = row.get(label_col, "")
            lab = lab_raw.strip().lower() if isinstance(lab_raw, str) else str(lab_raw).strip().lower()

            left = row_to_dedupe_record(row, LEFT_PREFIX)
            right = row_to_dedupe_record(row, RIGHT_PREFIX)

            if lab in match_values:
                if limit_match is None or len(match_pairs) < limit_match:
                    match_pairs.append([left, right])
            elif lab in distinct_values:
                if limit_distinct is None or len(distinct_pairs) < limit_distinct:
                    distinct_pairs.append([left, right])

            if limit_match is not None and limit_distinct is not None:
                if len(match_pairs) >= limit_match and len(distinct_pairs) >= limit_distinct:
                    break

    training = {"match": match_pairs, "distinct": distinct_pairs}

    with out_json_path.open("w", encoding="utf-8") as out:
        json.dump(training, out, ensure_ascii=False, indent=2)

    return training


if __name__ == "__main__":
    base_in = Path("../ground_truth/blocked_labeled_sets")
    base_out = Path("data_tot")
    strategies = ["brand_year", "brand_fuel_transmission_year"]

    for strat in strategies:
        in_dir = base_in / strat
        out_dir = base_out / strat
        out_dir.mkdir(parents=True, exist_ok=True)

        training = build_dedupe_labeled_pairs(in_dir / "train.csv", out_dir / "dedupe_training.json")
        val = build_dedupe_labeled_pairs(in_dir / "val.csv", out_dir / "dedupe_val.json")
        test = build_dedupe_labeled_pairs(in_dir / "test.csv", out_dir / "dedupe_test.json")

        print(
            strat,
            "| train match:", len(training["match"]), "| train distinct:", len(training["distinct"]),
            "| val match:", len(val["match"]), "| val distinct:", len(val["distinct"]),
            "| test match:", len(test["match"]), "| test distinct:", len(test["distinct"]),
        )
