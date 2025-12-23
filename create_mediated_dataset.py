from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Iterable, List, Tuple, Set

_DATE_YYYY_MM_DD = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_THOUSANDS_NUM_RE = re.compile(r"\b\d{1,3}(?:[,\.\s]\d{3})+\b")
_NON_ALNUM_RE = re.compile(r"[^0-9a-z\s]+")
_WS_RE = re.compile(r"\s+")
_VOWELS = set("aeiou")

@dataclass
class CanonicalRecord:
    id: str
    source_dataset: str
    vin: str
    brand: Optional[str]
    year: Optional[int]
    model: Optional[str]
    model_norm_full: Optional[str]
    model_norm_tokens: Optional[List[str]]
    mileage: Optional[float]
    price: Optional[float]
    color: Optional[str]
    transmission: Optional[str]
    drive_type: Optional[str]
    vehicle_type: Optional[str]
    fuel: Optional[str]
    engine_spec: Optional[str]
    latitude: Optional[float]
    longitude: Optional[float]
    is_new: Optional[bool]
    salvage: Optional[bool]
    listing_date: Optional[str]
    description: Optional[str]


def norm_str(x: Any) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    return s if s else None

def norm_casefold(x: Any) -> Optional[str]:
    s = norm_str(x)
    return s.casefold() if s else None


def parse_year(x: Any, *, min_year: int = 1886, max_year: int = 2026) -> Optional[int]:
    s = norm_str(x)
    if not s:
        return None
    
    try:
        y = int(float(s))
    except (ValueError, TypeError):
        return None

    if min_year <= y <= max_year:
        return y
    return None

def parse_float(x: Any) -> Optional[float]:
    s = norm_str(x)
    if not s:
        return None
    s = s.replace(",", "")
    s = re.sub(r"[^\d\.\-]+", "", s)
    if not s or s in {"-", ".", "-."}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_bool(x: Any) -> Optional[bool]:
    s = norm_str(x)
    if not s:
        return None
    sl = s.casefold()
    if sl in {"true", "t", "1", "yes", "y", "si", "sì"}:
        return True
    if sl in {"false", "f", "0", "no", "n"}:
        return False
    return None


def map_transmission(raw: Any) -> Optional[str]:
    s = norm_str(raw)
    if not s:
        return None
    su = s.strip().upper()
    sl = s.strip().casefold()
    if su == "A" or sl in {"automatic", "auto", "at", "automatica"}:
        return "automatic"
    if su == "M" or sl in {"manual", "mt", "man", "manuale"}:
        return "manual"
    return "other"


def map_vehicle_type(raw: Any) -> Optional[str]:
    s = norm_str(raw)
    if not s:
        return None
    sl = s.casefold().strip()
    if sl in {"suv/crossover", "suv", "offroad"}:
        return "suv"
    if sl in {"pickup truck", "pickup", "truck"}:
        return "pickup"
    if sl == "bus": return "van"
    return sl


def map_fuel(raw: Any) -> Optional[str]:
    s = norm_str(raw)
    if not s:
        return None
    sl = s.casefold().strip()
    lookup = {
        "biodisel": "diesel",
        "biodiesel": "diesel",
        "compressed natural gas": "other",
        "gasoline": "gas",
        "flex fuel vehicle": "other",
    }
    return lookup.get(sl, sl)


def parse_engine_spec(raw: Any) -> Optional[str]:
    s = norm_str(raw)
    if not s:
        return None
    sl = s.casefold()
    if re.search(r"\bother\b", sl):
        return "other"
    m = re.search(r"(\d{1,2})", sl)
    if not m:
        return "other"
    try:
        n = int(m.group(1))
    except ValueError:
        return "other"
    if n < 3 or n > 12:
        return "other"
    return str(n)


def norm_listing_date(raw: Any) -> Optional[str]:
    s = norm_str(raw)
    if not s:
        return None
    m = _DATE_YYYY_MM_DD.search(s)
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


def map_is_new_from_craigslist_condition(condition: Any) -> Optional[bool]:
    c = norm_casefold(condition)
    if c == "new":
        return True
    return False


def map_salvage_from_craigslist(condition: Any, title_status: Any) -> Optional[bool]:
    ts = norm_casefold(title_status)
    if ts:
        if ts in {"salvage", "rebuilt", "parts only"}:
            return True
        return False
    c = norm_casefold(condition)
    if c == "salvage":
        return True
    return False


def _model_step_a(raw: Any) -> Optional[str]:
    s0 = norm_str(raw)
    if not s0:
        return None
    s = unicodedata.normalize("NFKC", s0).casefold().strip()
    s = _THOUSANDS_NUM_RE.sub(" ", s)
    s = re.sub(r"[\W_]+", " ", s, flags=re.UNICODE)
    s = _NON_ALNUM_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s or None


def _is_id_like_token(tok: str) -> bool:
    if len(tok) < 12:
        return False
    has_alpha = any("a" <= c <= "z" for c in tok)
    has_digit = any(c.isdigit() for c in tok)
    if not (has_alpha and has_digit):
        return False
    vowels = sum(1 for c in tok if c in _VOWELS)
    return vowels == 0 or (vowels / max(len(tok), 1)) < 0.15


def _model_step_b(norm_full: Optional[str]) -> Tuple[Optional[List[str]], Optional[str]]:
    if not norm_full:
        return None, None
    tokens = [t for t in norm_full.split(" ") if t]
    filtered: List[str] = []
    for t in tokens:
        if len(t) <= 1:
            continue
        if t.isdigit() and len(t) >= 5:
            continue
        if _is_id_like_token(t):
            continue
        filtered.append(t)
    return (filtered if filtered else None)


def normalize_model(raw: Any) -> Tuple[Optional[str], Optional[List[str]], Optional[str]]:
    norm_full = _model_step_a(raw)
    norm_tokens = _model_step_b(norm_full)
    return norm_full, norm_tokens


def read_csv(path: str, delimiter: str = ",") -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        return list(reader)


def write_canonical_csv(path: str, records: Iterable[CanonicalRecord]) -> None:
    records_list = [asdict(r) for r in records]
    if not records_list:
        return

    for rec in records_list:
        for k, v in list(rec.items()):
            if isinstance(v, list):
                rec[k] = json.dumps(v, ensure_ascii=False)
            elif isinstance(v, bool):
                rec[k] = "true" if v else "false"

    fieldnames = list(records_list[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records_list)


def craigslist_mapping(row: Dict[str, str]) -> CanonicalRecord:
    source_id = norm_str(row.get("id"))
    vin = row.get("VIN")

    brand = _model_step_a(row.get("manufacturer"))
    year = parse_year(row.get("year"))

    model_raw = norm_str(row.get("model"))
    model_norm_full, model_norm_tokens = normalize_model(model_raw)

    mileage = parse_float(row.get("odometer"))
    price = parse_float(row.get("price"))
    if price is not None and price < 100:
        price = None

    color = norm_casefold(row.get("paint_color"))
    transmission = map_transmission(row.get("transmission"))

    drive_type = norm_casefold(row.get("drive"))
    vehicle_type = map_vehicle_type(row.get("type"))
    fuel = map_fuel(row.get("fuel"))
    engine_spec = parse_engine_spec(row.get("cylinders"))

    latitude = parse_float(row.get("lat"))
    longitude = parse_float(row.get("long"))

    condition = row.get("condition")
    title_status = row.get("title_status")

    is_new = map_is_new_from_craigslist_condition(condition)
    salvage = map_salvage_from_craigslist(condition, title_status)

    listing_date = norm_listing_date(row.get("posting_date"))
    description = norm_str(row.get("description"))

    return CanonicalRecord(
        id=f"{source_id}",
        source_dataset="craigslist",
        vin=vin,
        brand=brand,
        year=year,
        model=model_raw,
        model_norm_full=model_norm_full,
        model_norm_tokens=model_norm_tokens,
        mileage=mileage,
        price=price,
        color=color,
        transmission=transmission,
        drive_type=drive_type,
        vehicle_type=vehicle_type,
        fuel=fuel,
        engine_spec=engine_spec,
        latitude=latitude,
        longitude=longitude,
        is_new=is_new,
        salvage=salvage,
        listing_date=listing_date,
        description=description,
    )


def used_cars_mapping(row: Dict[str, str]) -> CanonicalRecord:
    source_id = norm_str(row.get("listing_id")) or ""
    vin = row.get("vin")

    brand = norm_str(row.get("make_name"))
    year = parse_year(row.get("year"))

    model_raw = norm_str(row.get("model_name"))
    model_norm_full, model_norm_tokens = normalize_model(model_raw)

    mileage = parse_float(row.get("mileage"))
    price = parse_float(row.get("price"))

    color = norm_casefold(row.get("listing_color"))
    transmission = map_transmission(row.get("transmission"))

    drive_type = norm_casefold(row.get("wheel_system"))
    vehicle_type = map_vehicle_type(row.get("body_type"))
    fuel = map_fuel(row.get("fuel_type"))
    engine_spec = parse_engine_spec(row.get("engine_cylinders"))

    latitude = parse_float(row.get("latitude"))
    longitude = parse_float(row.get("longitude"))

    is_new = parse_bool(row.get("is_new"))
    salvage = parse_bool(row.get("salvage"))

    listing_date = norm_listing_date(row.get("listed_date"))
    description = norm_str(row.get("description"))

    return CanonicalRecord(
        id=f"{source_id}",
        source_dataset="used_cars",
        vin=vin,
        brand=brand,
        year=year,
        model=model_raw,
        model_norm_full=model_norm_full,
        model_norm_tokens=model_norm_tokens,
        mileage=mileage,
        price=price,
        color=color,
        transmission=transmission,
        drive_type=drive_type,
        vehicle_type=vehicle_type,
        fuel=fuel,
        engine_spec=engine_spec,
        latitude=latitude,
        longitude=longitude,
        is_new=is_new,
        salvage=salvage,
        listing_date=listing_date,
        description=description,
    )


def run_pipeline(
    craigslist_path: str,
    used_cars_path: str,
    delimiter_craigslist: str = ",",
    delimiter_used_cars: str = ",",
    out_all_path: Optional[str] = None,
    out_missing_vins_path: Optional[str] = None,
) -> Tuple[List[CanonicalRecord], List[CanonicalRecord], dict]:

    rows_craigslist = read_csv(craigslist_path, delimiter=delimiter_craigslist)
    mapped_craigslist = [craigslist_mapping(r) for r in rows_craigslist]
    vin_set: Set[str] = {r.vin for r in mapped_craigslist if r.vin}

    rows_used_cars = read_csv(used_cars_path, delimiter=delimiter_used_cars)
    mapped_used_cars: List[CanonicalRecord] = []

    skipped_used_cars_no_vin = 0
    skipped_used_cars_not_in_craigslist = 0
    missing_vins: Set[str] = set()  

    for row in rows_used_cars:
        vin = row.get("VIn") or row.get("VIN") or row.get("vin")

        if not vin:
            skipped_used_cars_no_vin += 1
            continue

        if vin not in vin_set:
            skipped_used_cars_not_in_craigslist += 1
            missing_vins.add(vin)
            continue

        mapped_used_cars.append(used_cars_mapping(row))

    if out_all_path:
        write_canonical_csv(out_all_path, list(mapped_craigslist) + list(mapped_used_cars))

    if out_missing_vins_path:
        with open(out_missing_vins_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["vin"])
            for v in sorted(missing_vins):
                w.writerow([v])

    stats = {
        "craigslist_rows": len(rows_craigslist),
        "craigslist_mapped": len(mapped_craigslist),
        "craigslist_unique_vins": len(vin_set),
        "us_used_cars_rows": len(rows_used_cars),
        "us_used_cars_mapped_after_vin_filter": len(mapped_used_cars),
        "us_used_cars_skipped_no_vin": skipped_used_cars_no_vin,
        "us_used_cars_skipped_vin_not_in_craigslist": skipped_used_cars_not_in_craigslist,
        "us_used_cars_unique_vins_not_in_craigslist": len(missing_vins),
    }

    return mapped_craigslist, mapped_used_cars, stats


if __name__ == "__main__":
    craigslist, used_cars, stats = run_pipeline(
        craigslist_path="datasets_cleaned/intermediate/craigslist_deduped.csv",
        used_cars_path="datasets_cleaned/intermediate/us_used_cars_cleaned.csv",
        out_all_path="datasets_cleaned/mediated/mediated_dataset.csv",
        out_missing_vins_path="datasets_cleaned/mediated/no_linkage_records.csv",
    )
    print(stats)