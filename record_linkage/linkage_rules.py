from __future__ import annotations

import numpy as np
import pandas as pd
import recordlinkage
from typing import Optional

BASE_REQUIRED_COLS = [
    "brand", "color", "drive_type", "engine_spec", "fuel", "is_new",
    "latitude", "longitude", "mileage", "model_norm_full",
    "price", "salvage", "transmission", "vehicle_type", "year",
]

OPTIONAL_DATE_COLS = ["listing_date_days", "listing_date"]

def _to_float(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)

def _to_bool01(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int).astype(float)
    return pd.to_numeric(s, errors="coerce").astype(float)

def fuel_compatible(f1: str, f2: str) -> bool:
    if f1 in ("unknown", "other") or f2 in ("unknown", "other"):
        return True
    if f1 == f2:
        return True
    
    pair = {f1, f2}
    if pair <= {"hybrid", "petrol"}:
        return True
    return False

def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for id_col in ("id", "listing_id", "record_id"):
        if id_col in df.columns and df.index.name is None:
            df = df.set_index(id_col)
            break

    missing = [c for c in BASE_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "listing_date_days" not in df.columns and "listing_date" in df.columns:
        d = pd.to_datetime(df["listing_date"], errors="coerce", utc=True)
        df["listing_date_days"] = (d.view("int64") / (1e9 * 60 * 60 * 24)).astype(float)

    if "listing_date_days" not in df.columns:
        df["listing_date_days"] = np.nan

    df["latitude"] = _to_float(df["latitude"])
    df["longitude"] = _to_float(df["longitude"])
    df["mileage"] = _to_float(df["mileage"])
    df["price"] = _to_float(df["price"])
    df["listing_date_days"] = _to_float(df["listing_date_days"])
    df["year"] = _to_float(df["year"])
    df["engine_spec"] = _to_float(df["engine_spec"])
    
    df["is_new"] = _to_bool01(df["is_new"])
    df["salvage"] = _to_bool01(df["salvage"])

    return df

def _safe_rel_diff(a, b) -> np.ndarray:
    aa = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
    bb = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
    denom = np.maximum(np.abs(aa), np.abs(bb))
    out = np.abs(aa - bb) / denom
    out[denom == 0] = np.nan
    return out

def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    r = 6371.0088
    lat1 = np.asarray(lat1, dtype=float)
    lon1 = np.asarray(lon1, dtype=float)
    lat2 = np.asarray(lat2, dtype=float)
    lon2 = np.asarray(lon2, dtype=float)

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return r * c

def build_indexer() -> recordlinkage.Index:
    idx = recordlinkage.Index()
    idx.block("brand")
    return idx

def build_compare() -> recordlinkage.Compare:
    comp = recordlinkage.Compare()
    comp.string("brand", "brand", method="jarowinkler", label="brand_sim")
    comp.string("model_norm_full", "model_norm_full", method="jarowinkler", label="model_jw")
    comp.string("model_norm_full", "model_norm_full", method="qgram", label="model_qg")
    comp.exact("vehicle_type", "vehicle_type", label="type_exact")
    comp.exact("fuel", "fuel", label="fuel_exact")
    comp.exact("transmission", "transmission", label="trans_exact")
    comp.exact("drive_type", "drive_type", label="drive_exact")
    comp.exact("color", "color", label="color_exact")
    comp.exact("engine_spec", "engine_spec", label="cyl_exact")
    comp.exact("is_new", "is_new", label="is_new_exact")
    comp.exact("salvage", "salvage", label="salvage_exact")
    return comp

def add_custom_features(features: pd.DataFrame, df_left: pd.DataFrame, df_right: pd.DataFrame) -> pd.DataFrame:
    li = features.index.get_level_values(0)
    ri = features.index.get_level_values(1)

    L = df_left.loc[li]
    R = df_right.loc[ri]

    out = features.copy()
    out["model_sim"] = np.maximum(out["model_jw"].fillna(0.0), out["model_qg"].fillna(0.0))

    def both_present(col: str) -> pd.Series:
        return L[col].notna().values & R[col].notna().values

    out["fuel_both_present"] = both_present("fuel")
    out["trans_both_present"] = both_present("transmission")
    out["drive_both_present"] = both_present("drive_type")
    out["color_both_present"] = both_present("color")
    out["type_both_present"] = both_present("vehicle_type")
    out["cyl_both_present"] = both_present("engine_spec")
    out["year_both_present"] = both_present("year")
    out["price_both_present"] = both_present("price")
    out["mileage_both_present"] = both_present("mileage")
    out["date_both_present"] = both_present("listing_date_days")
    out["geo_both_present"] = both_present("latitude") & both_present("longitude")

    out["year_diff"] = np.abs(L["year"].values - R["year"].values)
    out["date_diff_days"] = np.abs(L["listing_date_days"].values - R["listing_date_days"].values)
    out["price_rel_diff"] = _safe_rel_diff(L["price"], R["price"])
    out["mileage_rel_diff"] = _safe_rel_diff(L["mileage"], R["mileage"])

    geo_km = np.full(len(out), np.nan, dtype=float)
    mask_geo = out["geo_both_present"].values
    if mask_geo.any():
        geo_km[mask_geo] = _haversine_km(
            L.loc[mask_geo, "latitude"], L.loc[mask_geo, "longitude"],
            R.loc[mask_geo, "latitude"], R.loc[mask_geo, "longitude"],
        )
    out["geo_km"] = geo_km

    cyl_diff = np.full(len(out), np.nan, dtype=float)
    mask_cyl = out["cyl_both_present"].values
    if mask_cyl.any():
        cyl_diff[mask_cyl] = np.abs(L.loc[mask_cyl, "engine_spec"].values - R.loc[mask_cyl, "engine_spec"].values)
    out["cyl_diff"] = cyl_diff
    out["cyl_match"] = (out["cyl_both_present"] & (out["cyl_diff"] == 0)).astype(int)

    fL = L["fuel"].values
    fR = R["fuel"].values
    compat = np.array([fuel_compatible(a, b) for a, b in zip(fL, fR)], dtype=bool)
    out["fuel_compat"] = compat.astype(int)

    out["fuel_mismatch"] = (out["fuel_both_present"] & (out["fuel_compat"] == 0)).astype(int)
    out["type_mismatch"] = (out["type_both_present"] & (out["type_exact"] == 0)).astype(int)
    out["trans_mismatch"] = (out["trans_both_present"] & (out["trans_exact"] == 0)).astype(int)
    out["drive_mismatch"] = (out["drive_both_present"] & (out["drive_exact"] == 0)).astype(int)

    return out


def predict_links_rules(features: pd.DataFrame) -> pd.MultiIndex:
    f = features.copy()
    
    y_diff = f["year_diff"].fillna(99)
    price_diff = f["price_rel_diff"].fillna(0.5)
    mile_diff = f["mileage_rel_diff"].fillna(0.5)

    gate_text = (f["brand_sim"] >= 0.85) & (f["model_sim"] >= 0.80)
    
    context_ok = (price_diff < 0.3) & (y_diff <= 1)
    gate_context = (f["brand_sim"] >= 0.85) & (f["model_sim"] >= 0.65) & context_ok
    
    gate_structured = (
        (f["brand_sim"] >= 0.95) &          
        (y_diff <= 1) &                     
        (price_diff <= 0.15) &              
        (f["price_both_present"] == 1)      
    )
    
    gate = (gate_text | gate_context | gate_structured)
    
    year_exact = (y_diff == 0)
    year_close = (y_diff <= 1)
    
    price_match_strict = (price_diff <= 0.05) | (f["price_both_present"] == 0)
    price_match_loose  = (price_diff <= 0.20) | (f["price_both_present"] == 0)
    
    mile_match_strict  = (mile_diff <= 0.05) | (f["mileage_both_present"] == 0)
    mile_match_loose   = (mile_diff <= 0.15) | (f["mileage_both_present"] == 0)

    date_concurrent = (f["date_diff_days"].fillna(999) <= 5) 
    geo_very_close = (f["geo_km"].fillna(999) <= 10.0)
    
    r1 = (
        year_exact & (f["model_sim"] >= 0.85) & price_match_strict &
        mile_match_strict & (f["fuel_compat"] == 1)
    )

    r2 = (
        year_close & (f["model_sim"] >= 0.80) & price_match_loose &
        mile_match_loose & (f["type_exact"] == 1) & (f["trans_mismatch"] == 0)
    )

    r3 = (
        (geo_very_close | date_concurrent) & year_close & (f["model_sim"] >= 0.75) &
        price_match_loose & (f["cyl_match"] != 0) 
    )
    
    specs_match = ((f["cyl_match"] == 1) & (f["trans_exact"] == 1) & (f["drive_exact"] == 1))
    r4 = (year_close & specs_match & (f["brand_sim"] >= 0.9) & price_match_loose)


    match_mask = gate & (r1 | r2 | r3 | r4)
    return f.index[match_mask]

def run_recordlinkage(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    candidate_links: Optional[pd.MultiIndex] = None,
) -> pd.MultiIndex:
    
    df_left = ensure_schema(df_left)
    df_right = ensure_schema(df_right)

    if candidate_links is None:
        indexer = build_indexer()
        candidate_links = indexer.index(df_left, df_right)

    comp = build_compare()
    feats = comp.compute(candidate_links, df_left, df_right)
    feats = add_custom_features(feats, df_left, df_right)
    pred_links = predict_links_rules(feats)

    return pred_links