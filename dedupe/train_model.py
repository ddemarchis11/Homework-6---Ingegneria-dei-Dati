import re
import argparse
import json
import pickle
from pathlib import Path
from datetime import datetime, date

import dedupe
import dedupe.variables  # type: ignore

from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

EPOCH = date(1970, 1, 1)

def date_to_days(s):
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    d = datetime.strptime(s[:10], "%Y-%m-%d").date()
    return (d - EPOCH).days

fields = [
    dedupe.variables.String("brand", has_missing=True),
    dedupe.variables.Price("year", has_missing=True),
    dedupe.variables.String("model_norm_full", has_missing=True),
    dedupe.variables.Price("mileage", has_missing=True),
    dedupe.variables.Price("price", has_missing=True),
    
    dedupe.variables.Categorical("color", 
                                 categories=['red', 'black', 'white', 'blue', 'orange', 'purple', 'green', 'yellow', 'custom', 'silver', 'grey', 'brown', 'gray', 'unknown', 'gold', 'teal'], 
                                 has_missing=True),
    
    dedupe.variables.Categorical("transmission", 
                                 categories=['manual', 'automatic', 'other'], 
                                 has_missing=True),
    
    dedupe.variables.Categorical("fuel", 
                                 categories=['gas', 'other', 'diesel', 'hybrid', 'electric', 'biodiesel'], 
                                 has_missing=True),
    
    dedupe.variables.Categorical("drive_type", 
                                 categories=['4wd', 'rwd', 'fwd', 'awd', '4x2'], 
                                 has_missing=True),
    
    dedupe.variables.Categorical("vehicle_type", 
                                 categories=['suv', 'convertible', 'coupe', 'other', 'sedan', 'pickup', 'wagon', 'hatchback', 'mini-van', 'van', 'suv / crossover', 'minivan'], 
                                 has_missing=True),

    dedupe.variables.Price("engine_spec", has_missing=True),
    dedupe.variables.LatLong("location", has_missing=True),
    dedupe.variables.Categorical("is_new", categories=[True, False], has_missing=True),
    dedupe.variables.Categorical("salvage", categories=[True, False], has_missing=True),
    dedupe.variables.Price("listing_date_days", has_missing=True),
]

def _to_int_or_none(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    s = str(v).strip()
    if not s:
        return None

    m = re.search(r"[-+]?\d+(?:[.,]\d+)?", s)
    if not m:
        return None
    num = m.group(0).replace(",", ".")
    try:
        return int(float(num))
    except ValueError:
        return None

def add_derived_fields(rec: dict) -> None:
    if "location" not in rec:
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        rec["location"] = (lat, lon) if (lat is not None and lon is not None) else None

    if "engine_spec" in rec:
        rec["engine_spec"] = _to_int_or_none(rec["engine_spec"])

    if "listing_date_days" in rec:
        v = rec["listing_date_days"]
        if v is None or v == "":
            rec["listing_date_days"] = None
        else:
            rec["listing_date_days"] = float(v)

def load_training_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        training_data = json.load(f)
    for cat in ("match", "distinct"):
        for a, b in training_data.get(cat, []):
            add_derived_fields(a)
            add_derived_fields(b)
    matches = training_data.get("match", [])
    distincts = training_data.get("distinct", [])
    examples = matches + distincts
    y = [1] * len(matches) + [0] * len(distincts)
    return examples, y, len(matches), len(distincts)

def build_classifier(mode: str):
    if mode == "linear":
        return GridSearchCV(
            LogisticRegression(max_iter=10000, solver="lbfgs"),
            param_grid={"C": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]},
            scoring="f1",
            n_jobs=-1,
        )
    if mode == "nonlinear":
        return GridSearchCV(
            HistGradientBoostingClassifier(random_state=42),
            param_grid={"max_depth": [3, 6, None], "learning_rate": [0.05, 0.1], "max_iter": [200, 400]},
            scoring="average_precision",
            n_jobs=-1,
        )
    raise ValueError("mode must be 'linear' or 'nonlinear'")

def train_and_save(training_file: Path, out_path: Path, mode: str):
    examples, y, n_match, n_distinct = load_training_json(training_file)

    deduper = dedupe.Dedupe(fields)
    deduper.classifier = build_classifier(mode)

    X = deduper.data_model.distances(examples)
    deduper.classifier.fit(X, y)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(deduper.data_model, f)
        pickle.dump(deduper.classifier, f)
        pickle.dump([], f)

    return n_match, n_distinct

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["linear", "nonlinear"], default="nonlinear")
    ap.add_argument("--in_root", default="data_tot")
    ap.add_argument("--out_root", default="models_total")
    ap.add_argument("--strategies", nargs="*", default=["brand_year", "brand_fuel_transmission_year"])
    args = ap.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)

    for strat in args.strategies:
        train_file = in_root / strat / "dedupe_training.json"
        if not train_file.exists():
            continue

        out_path = out_root / strat / f"learned_settings_classifier_only__{args.mode}.pkl"
        n_match, n_distinct = train_and_save(train_file, out_path, args.mode)

        print(f"{strat} | mode={args.mode} | match={n_match} distinct={n_distinct} | saved={out_path}")

if __name__ == "__main__":
    main()
