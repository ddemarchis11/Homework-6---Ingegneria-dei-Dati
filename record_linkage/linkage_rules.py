from __future__ import annotations

import numpy as np
import pandas as pd
import recordlinkage
from recordlinkage.base import BaseCompareFeature

TRAIN_PARAMS = {
    "T_TIME_THRESHOLD": 30.0,
    "TH_PRICE_NEAR": 0.05,
    "TH_MILEAGE_NEAR": 0.05,
    "TH_PRICE_FAR": 0.25,
    "TH_MILEAGE_FAR": 0.20,
    "TH_GEO_MAX_KM": 15.0,
    "TH_MODEL_COSINE": 0.70,
    "MIN_MATCH_SCORE": 0.60,
}

EXACT_FIELDS = [
    "brand",
    "drive_type",
    "engine_spec",
    "fuel",
    "is_new",
    "salvage",
    "transmission",
    "vehicle_type",
    "year",
]


def compute_rel_diff(s_left: pd.Series, s_right: pd.Series) -> pd.Series:
    aa = pd.to_numeric(s_left, errors="coerce").to_numpy(dtype=float)
    bb = pd.to_numeric(s_right, errors="coerce").to_numpy(dtype=float)
    denom = np.maximum(np.abs(aa), np.abs(bb))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.abs(aa - bb) / denom
    out[(denom == 0) & np.isfinite(denom)] = 0.0
    out[~np.isfinite(out)] = np.nan
    return pd.Series(out, index=s_left.index)


def compute_abs_diff(s_left: pd.Series, s_right: pd.Series) -> pd.Series:
    aa = pd.to_numeric(s_left, errors="coerce").to_numpy(dtype=float)
    bb = pd.to_numeric(s_right, errors="coerce").to_numpy(dtype=float)
    out = np.abs(aa - bb)
    out[~np.isfinite(out)] = np.nan
    return pd.Series(out, index=s_left.index)


class HaversineFeature(BaseCompareFeature):
    def _compute_vectorized(self, lat_l, lon_l, lat_r, lon_r):
        r = 6371.0088
        lat1, lon1, lat2, lon2 = map(np.radians, [lat_l, lon_l, lat_r, lon_r])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        c = 2 * np.arcsin(np.sqrt(a))
        out = r * c
        out[~np.isfinite(out)] = np.nan
        return out


def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "listing_date_days" not in df.columns and "listing_date" in df.columns:
        d = pd.to_datetime(df["listing_date"], errors="coerce", utc=True)
        df["listing_date_days"] = (d.view("int64") / (1e9 * 60 * 60 * 24)).astype(float)

    cols_float = ["latitude", "longitude", "mileage", "price", "year", "listing_date_days"]
    for c in cols_float:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    return df


def classify_with_rules(features: pd.DataFrame) -> pd.MultiIndex:
    f = features.copy()
    p = TRAIN_PARAMS

    if "date_diff" not in f.columns:
        raise ValueError("Missing required feature: date_diff")

    d_diff = f["date_diff"].fillna(0)
    is_far = d_diff >= p["T_TIME_THRESHOLD"]

    numerator = np.zeros(len(f), dtype=float)
    denominator = np.zeros(len(f), dtype=float)

    def is_present(col_name: str) -> np.ndarray:
        return f[col_name].notna().to_numpy()

    if "price_rel_diff" in f.columns:
        pres = is_present("price_rel_diff")
        th = np.where(is_far.to_numpy(), p["TH_PRICE_FAR"], p["TH_PRICE_NEAR"])
        ok = (f["price_rel_diff"].to_numpy() <= th) & pres
        numerator += ok.astype(float)
        denominator += pres.astype(float)

    if "mileage_rel_diff" in f.columns:
        pres = is_present("mileage_rel_diff")
        th = np.where(is_far.to_numpy(), p["TH_MILEAGE_FAR"], p["TH_MILEAGE_NEAR"])
        ok = (f["mileage_rel_diff"].to_numpy() <= th) & pres
        numerator += ok.astype(float)
        denominator += pres.astype(float)

    if "model_cos" in f.columns:
        pres = is_present("model_cos")
        ok = (f["model_cos"].to_numpy() >= p["TH_MODEL_COSINE"]) & pres
        numerator += ok.astype(float)
        denominator += pres.astype(float)

    if "geo_km" in f.columns:
        pres = is_present("geo_km")
        ok = (f["geo_km"].to_numpy() <= p["TH_GEO_MAX_KM"]) & pres
        numerator += ok.astype(float)
        denominator += pres.astype(float)

    if "color_exact" in f.columns:
        pres = is_present("color_exact")
        ok = ((f["color_exact"].to_numpy() == 1.0) | is_far.to_numpy()) & pres
        numerator += ok.astype(float)
        denominator += pres.astype(float)

    for field in EXACT_FIELDS:
        col = f"{field}_exact"
        if col in f.columns:
            pres = is_present(col)
            ok = (f[col].to_numpy() == 1.0) & pres
            numerator += ok.astype(float)
            denominator += pres.astype(float)

    with np.errstate(divide="ignore", invalid="ignore"):
        score = numerator / denominator
    score[(denominator == 0) | (~np.isfinite(score))] = 0.0

    return f.index[score >= p["MIN_MATCH_SCORE"]]


def compute_features(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    candidate_links: pd.MultiIndex,
) -> pd.DataFrame:
    if candidate_links is None:
        raise ValueError("candidate_links required")

    df_left = ensure_schema(df_left)
    df_right = ensure_schema(df_right)

    compare = recordlinkage.Compare()

    if "model_norm_full" in df_left.columns and "model_norm_full" in df_right.columns:
        compare.string("model_norm_full", "model_norm_full", method="cosine", label="model_cos", missing_value=np.nan)

    if "color" in df_left.columns and "color" in df_right.columns:
        compare.exact("color", "color", label="color_exact", missing_value=np.nan)

    if "price" in df_left.columns and "price" in df_right.columns:
        compare.compare_vectorized(compute_rel_diff, "price", "price", label="price_rel_diff")

    if "mileage" in df_left.columns and "mileage" in df_right.columns:
        compare.compare_vectorized(compute_rel_diff, "mileage", "mileage", label="mileage_rel_diff")

    if "listing_date_days" in df_left.columns and "listing_date_days" in df_right.columns:
        compare.compare_vectorized(compute_abs_diff, "listing_date_days", "listing_date_days", label="date_diff")
    else:
        raise ValueError("Missing listing_date or listing_date_days")

    if (
        "latitude" in df_left.columns
        and "longitude" in df_left.columns
        and "latitude" in df_right.columns
        and "longitude" in df_right.columns
    ):
        compare.add(HaversineFeature(["latitude", "longitude"], ["latitude", "longitude"], label="geo_km"))

    for field in EXACT_FIELDS:
        if field in df_left.columns and field in df_right.columns:
            compare.exact(field, field, label=f"{field}_exact", missing_value=np.nan)

    return compare.compute(candidate_links, df_left, df_right)


def run_recordlinkage(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    candidate_links: pd.MultiIndex,
) -> pd.MultiIndex:
    features = compute_features(df_left, df_right, candidate_links)
    return classify_with_rules(features)
