#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd


def first_non_null(series: pd.Series):
    s = series.dropna()
    s = s[~(s.astype(str).str.strip() == "")]
    return s.iloc[0] if len(s) else np.nan


def prefer_longest(series: pd.Series):
    s = series.dropna().astype(str)
    s = s[s.str.strip() != ""]
    if not len(s):
        return np.nan
    return s.iloc[s.str.len().argmax()]


def build_records_from_pairs(df_pairs: pd.DataFrame) -> pd.DataFrame:
    left_cols = [c for c in df_pairs.columns if c.startswith("left_")]
    right_cols = [c for c in df_pairs.columns if c.startswith("right_")]

    if not left_cols or not right_cols:
        raise ValueError("Non trovo colonne left_* e/o right_* nel CSV di input.")

    dfL = df_pairs[left_cols].copy()
    dfR = df_pairs[right_cols].copy()

    dfL.columns = [c.replace("left_", "", 1) for c in dfL.columns]
    dfR.columns = [c.replace("right_", "", 1) for c in dfR.columns]

    records_raw = pd.concat([dfL, dfR], ignore_index=True)

    key = ["source_dataset", "source_id"]
    if not all(k in records_raw.columns for k in key):
        raise ValueError("Mi aspetto colonne left_source_dataset/left_source_id e right_* equivalenti.")

    agg = {}
    for c in records_raw.columns:
        if c in key:
            continue
        if c in {"description", "model_norm_full", "model", "model_norm_tokens"}:
            agg[c] = prefer_longest
        else:
            agg[c] = first_non_null

    records = records_raw.groupby(key, dropna=False, as_index=False).agg(agg)

    cols = [c for c in records.columns if c != "record_id"]
    return records[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_pairs_csv", required=True, help="CSV con coppie (left_*/right_*)")
    ap.add_argument("--output_records_csv", required=True, help="CSV output con record deduplicati")
    ap.add_argument("--encoding", default="utf-8")
    args = ap.parse_args()

    df_pairs = pd.read_csv(args.input_pairs_csv, encoding=args.encoding)

    df_records = build_records_from_pairs(df_pairs)

    df_records.to_csv(args.output_records_csv, index=False, encoding=args.encoding)
    print(f"[OK] Salvati {len(df_records)} record in: {args.output_records_csv}")


if __name__ == "__main__":
    main()
