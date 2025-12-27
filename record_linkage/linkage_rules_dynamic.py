from __future__ import annotations

import json
import time
import itertools
import numpy as np
import pandas as pd
import recordlinkage
from pathlib import Path
from typing import Optional

BASE_DATA_DIR = Path("data")
OUTPUT_DIR = Path("tuning_results")

BASE_REQUIRED_COLS = [
    "brand", "color", "drive_type", "engine_spec", "fuel", "is_new",
    "latitude", "longitude", "mileage", "model_norm_full",
    "price", "salvage", "transmission", "vehicle_type", "year",
]

def _to_float(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)

def _to_bool01(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    ss = s.astype(str).str.strip().str.lower()
    out = ss.map({"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0})
    out = out.fillna(pd.to_numeric(s, errors="coerce"))
    return out.astype("Int64").astype(float)

def fuel_compatible(f1: str, f2: str) -> bool:
    if pd.isna(f1) or pd.isna(f2) or f1 in ("unknown", "other") or f2 in ("unknown", "other"): return True
    if f1 == f2: return True
    return False

def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "listing_date_days" not in df.columns and "listing_date" in df.columns:
        d = pd.to_datetime(df["listing_date"], errors="coerce", utc=True)
        df["listing_date_days"] = (d.view("int64") / (1e9 * 60 * 60 * 24)).astype(float)
    if "listing_date_days" not in df.columns:
        df["listing_date_days"] = np.nan

    for col in BASE_REQUIRED_COLS:
        if col not in df.columns:
            df[col] = np.nan

    df["brand"] = df["brand"]
    df["model_norm_full"] = df["model_norm_full"]
    df["color"] = df["color"]
    df["drive_type"] = df["drive_type"]
    df["fuel"] = df["fuel"]
    df["transmission"] = df["transmission"]
    df["vehicle_type"] = df["vehicle_type"]
    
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
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.abs(aa - bb) / denom
        out[denom == 0] = np.nan
    return out

def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    r = 6371.0088
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    a = np.clip(a, 0, 1)
    c = 2 * np.arcsin(np.sqrt(a))
    return r * c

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

    def get_vals(df_aligned, col_name):
        return df_aligned[col_name].values

    def both_present(col):
        vL = get_vals(L, col)
        vR = get_vals(R, col)
        return pd.notna(vL) & pd.notna(vR)

    out["price_both_present"] = both_present("price")
    out["mileage_both_present"] = both_present("mileage")
    out["geo_both_present"] = both_present("latitude") & both_present("longitude")

    out["year_diff"] = np.abs(get_vals(L, "year") - get_vals(R, "year"))
    out["date_diff_days"] = np.abs(get_vals(L, "listing_date_days") - get_vals(R, "listing_date_days"))
    out["price_rel_diff"] = _safe_rel_diff(L["price"], R["price"])
    out["mileage_rel_diff"] = _safe_rel_diff(L["mileage"], R["mileage"])

    geo_km = np.full(len(out), np.nan, dtype=float)
    mask_geo = out["geo_both_present"].values.astype(bool)
    
    if mask_geo.any():
        lat1 = get_vals(L, "latitude").astype(float)
        lon1 = get_vals(L, "longitude").astype(float)
        lat2 = get_vals(R, "latitude").astype(float)
        lon2 = get_vals(R, "longitude").astype(float)
        
        geo_km[mask_geo] = _haversine_km(
            lat1[mask_geo], lon1[mask_geo],
            lat2[mask_geo], lon2[mask_geo]
        )
    out["geo_km"] = geo_km

    cyl_diff = np.full(len(out), np.nan, dtype=float)
    mask_cyl = both_present("engine_spec")
    
    if mask_cyl.any():
        c1 = get_vals(L, "engine_spec")
        c2 = get_vals(R, "engine_spec")
        cyl_diff[mask_cyl] = np.abs(c1[mask_cyl] - c2[mask_cyl])
        
    out["cyl_match"] = (mask_cyl & (cyl_diff == 0)).astype(int)

    fL, fR = get_vals(L, "fuel"), get_vals(R, "fuel")
    out["fuel_compat"] = [fuel_compatible(a, b) for a, b in zip(fL, fR)]
    
    trans_exact = (out["trans_exact"] == 1).values
    trans_present = both_present("transmission")
    out["trans_mismatch"] = (trans_present & (~trans_exact)).astype(int)
    
    return out

def predict_links_dynamic(features: pd.DataFrame, params: dict) -> pd.MultiIndex:
    f = features.copy()
    
    p_mod_high  = params.get("model_sim_high", 0.85)
    p_mod_med   = params.get("model_sim_med", 0.80)
    p_mod_low   = params.get("model_sim_low", 0.65)
    p_pr_strict = params.get("price_tol_strict", 0.05)
    p_pr_loose  = params.get("price_tol_loose", 0.20)
    
    y_diff = f["year_diff"].fillna(99)
    price_diff = f["price_rel_diff"].fillna(0.5)
    mile_diff = f["mileage_rel_diff"].fillna(0.5)

    gate_text = (f["brand_sim"] >= 0.85) & (f["model_sim"] >= p_mod_med)
    context_ok = (price_diff < 0.3) & (y_diff <= 1)
    gate_context = (f["brand_sim"] >= 0.85) & (f["model_sim"] >= p_mod_low) & context_ok
    gate_structured = (
        (f["brand_sim"] >= 0.95) & (y_diff <= 1) & 
        (price_diff <= 0.15) & (f["price_both_present"] == 1)
    )
    gate = (gate_text | gate_context | gate_structured)
    
    year_exact = (y_diff == 0)
    year_close = (y_diff <= 1)
    price_strict = (price_diff <= p_pr_strict) | (f["price_both_present"] == 0)
    price_loose  = (price_diff <= p_pr_loose) | (f["price_both_present"] == 0)
    mile_strict  = (mile_diff <= 0.05) | (f["mileage_both_present"] == 0)
    mile_loose   = (mile_diff <= 0.15) | (f["mileage_both_present"] == 0)
    geo_ok = (f["geo_km"].fillna(999) <= 10.0) | (f["date_diff_days"].fillna(999) <= 5)

    r1 = year_exact & (f["model_sim"] >= p_mod_high) & price_strict & mile_strict & (f["fuel_compat"] == 1)
    r2 = year_close & (f["model_sim"] >= p_mod_med) & price_loose & mile_loose & (f["type_exact"] == 1) & (f["trans_mismatch"] == 0)
    r3 = geo_ok & year_close & (f["model_sim"] >= 0.75) & price_loose & (f["cyl_match"] != 0)
    specs_match = (f["cyl_match"] == 1) & (f["trans_exact"] == 1) & (f["drive_exact"] == 1)
    r4 = year_close & specs_match & (f["brand_sim"] >= 0.9) & price_loose

    return f.index[gate & (r1 | r2 | r3 | r4)]

def run_grid_search(features: pd.DataFrame, true_links: pd.MultiIndex):
    param_grid = {
        "model_sim_high": [0.85, 0.90, 0.95],      
        "model_sim_med":  [0.75, 0.80],            
        "model_sim_low":  [0.60, 0.65, 0.70],     
        "brand_sim_strict": [0.90, 0.95],          
        
        "price_tol_strict":[0.03, 0.05, 0.10],    
        "price_tol_loose": [0.15, 0.20, 0.25],     
        "price_tol_gate_c": [0.10, 0.15],          
        "mile_tol_strict": [0.05, 0.10],          
        "mile_tol_loose":  [0.15, 0.25],          
        
        "geo_dist_km": [10.0, 30.0, 50.0],         
        "date_diff_days": [5, 15, 30]             
    }

    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    print(f" -> Testing {len(combinations)} combinazioni")
    
    results = []
    true_set = set(true_links)

    for i, params in enumerate(combinations):
        pred_index = predict_links_dynamic(features, params)
        pred_set = set(pred_index)
        
        tp = len(pred_set.intersection(true_set))
        fp = len(pred_set.difference(true_set))
        fn = len(true_set.difference(pred_set))
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        
        results.append({**params, "precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn})
        
        if (i + 1) % 1000 == 0:
            best_curr = max(r['f1'] for r in results)
            print(f"    ...iter {i+1}/{len(combinations)} | Best F1 temp: {best_curr:.4f}")

    return pd.DataFrame(results)

def process_strategy_split(strategy: str, split: str = "train"):
    data_dir = BASE_DATA_DIR / strategy / split
    if not data_dir.exists():
        print(f"[SKIP] Cartella non trovata: {data_dir}")
        return

    print(f"\n[{strategy.upper()} - {split.upper()}] Caricamento dati...")
    
    try:
        df_left = pd.read_csv(data_dir / "left_table.csv", index_col=0, low_memory=False)
        df_right = pd.read_csv(data_dir / "right_table.csv", index_col=0, low_memory=False)
        pairs_df = pd.read_csv(data_dir / "pairs_with_label.csv", low_memory=False)
    except FileNotFoundError as e:
        print(f"[ERROR] File mancanti in {data_dir}: {e}")
        return

    df_left.index = df_left.index.astype(str)
    df_right.index = df_right.index.astype(str)
    pairs_df["left_id"] = pairs_df["left_id"].astype(str)
    pairs_df["right_id"] = pairs_df["right_id"].astype(str)

    candidate_links = pd.MultiIndex.from_frame(pairs_df[["left_id", "right_id"]])
    true_links_df = pairs_df[pairs_df["label"] == 1]
    true_links = pd.MultiIndex.from_frame(true_links_df[["left_id", "right_id"]])
    
    print(f" -> Entità L: {len(df_left)}, R: {len(df_right)}")
    print(f" -> Coppie candidate: {len(candidate_links)}")
    print(f" -> Match reali (Ground Truth): {len(true_links)}")

    print(" -> Pulizia schema e calcolo features...")
    df_left = ensure_schema(df_left)
    df_right = ensure_schema(df_right)
    
    comp = build_compare()
    features = comp.compute(candidate_links, df_left, df_right)
    features = add_custom_features(features, df_left, df_right)

    print(" -> Avvio Grid Search...")
    start_t = time.time()
    df_results = run_grid_search(features, true_links)
    
    out_path = OUTPUT_DIR / strategy
    out_path.mkdir(parents=True, exist_ok=True)
    
    best_row = df_results.loc[df_results["f1"].idxmax()]
    best_params = best_row.drop(["precision", "recall", "f1", "tp", "fp", "fn"]).to_dict()
    
    csv_out = out_path / f"tuning_metrics_{split}.csv"
    df_results.sort_values("f1", ascending=False).to_csv(csv_out, index=False)
    
    json_out = out_path / f"best_params_{split}.json"
    with open(json_out, "w") as f:
        json.dump(best_params, f, indent=4)

    print(f" -> COMPLETATO in {time.time() - start_t:.1f}s")
    print(f" -> Best F1: {best_row['f1']:.4f}")
    print(f" -> Salvato in: {out_path}")

def main():
    if not BASE_DATA_DIR.exists():
        print(f"[ERROR] Cartella {BASE_DATA_DIR} non trovata.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    strategies = [d.name for d in BASE_DATA_DIR.iterdir() if d.is_dir()]
    
    if not strategies:
        print("[WARN] Nessuna sottocartella trovata in data/.")
        return

    for strat in strategies:
        process_strategy_split(strat, split="train")

if __name__ == "__main__":
    main()