import json
import pickle
from datetime import datetime, date

import dedupe
import dedupe.variables  # type: ignore

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

TRAINING_FILE = "dedupe_training.json"
SETTINGS_FILE = "learned_settings_classifier_only"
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
    dedupe.variables.String("color", has_missing=True),
    dedupe.variables.String("transmission", has_missing=True),
    dedupe.variables.String("fuel", has_missing=True),
    dedupe.variables.String("drive_type", has_missing=True),
    dedupe.variables.String("vehicle_type", has_missing=True),
    dedupe.variables.String("engine_spec", has_missing=True),
    dedupe.variables.LatLong("location", has_missing=True),
    dedupe.variables.Categorical("is_new", categories=[True, False], has_missing=True),
    dedupe.variables.Categorical("salvage", categories=[True, False], has_missing=True),
    dedupe.variables.Price("listing_date_days", has_missing=True),
]

def add_derived_fields(rec: dict) -> None:
    if "location" not in rec:
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        rec["location"] = (lat, lon) if (lat is not None and lon is not None) else None

    if "listing_date_days" in rec:
        v = rec["listing_date_days"]
        if v is None or v == "":
            rec["listing_date_days"] = None
        else:
            rec["listing_date_days"] = float(v)

with open(TRAINING_FILE, "r", encoding="utf-8") as f:
    training_data = json.load(f)

for cat in ("match", "distinct"):
    for a, b in training_data.get(cat, []):
        add_derived_fields(a)
        add_derived_fields(b)

matches = training_data.get("match", [])
distincts = training_data.get("distinct", [])
examples = matches + distincts
y = [1] * len(matches) + [0] * len(distincts)

deduper = dedupe.Dedupe(fields)
deduper.classifier = GridSearchCV(
    LogisticRegression(max_iter=10000, solver="lbfgs"),
    param_grid={"C": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]},
    scoring="f1",
    n_jobs=-1,
)
# from sklearn.ensemble import HistGradientBoostingClassifier
# deduper.classifier = GridSearchCV(
#     HistGradientBoostingClassifier(random_state=42),
#     param_grid={"max_depth":[3,6,None], "learning_rate":[0.05,0.1], "max_iter":[200,400]},
#     scoring="average_precision",
#     n_jobs=-1
# )

X = deduper.data_model.distances(examples)
deduper.classifier.fit(X, y)

with open(SETTINGS_FILE, "wb") as f:
    pickle.dump(deduper.data_model, f)
    pickle.dump(deduper.classifier, f)
    pickle.dump([], f) 

print("OK. Salvato:", SETTINGS_FILE)
