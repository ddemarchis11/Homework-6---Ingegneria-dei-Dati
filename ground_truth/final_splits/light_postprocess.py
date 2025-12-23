import pandas as pd
from pathlib import Path

EPOCH = pd.Timestamp("1970-01-01")

def _to_dt(s) -> pd.Timestamp:
    if pd.isna(s):
        return pd.NaT
    s = str(s).strip()
    if not s:
        return pd.NaT
    return pd.to_datetime(s[:10], format="%Y-%m-%d", errors="coerce")

def post_process_pairs(in_path: str, out_path: str | None = None) -> None:
    in_file = Path(in_path)
    out_file = Path(out_path) if out_path else in_file.with_name(f"{in_file.stem}.csv")

    df = pd.read_csv(in_file)

    cols_to_drop = [c for c in ["description", "left_description", "right_description"] if c in df.columns]
    cols_to_drop += [c for c in [
        "id1", "id2",
        "left_source_dataset", "left_source_id",
        "right_source_dataset", "right_source_id",
    ] if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    left_dt = df["left_listing_date"].map(_to_dt)
    right_dt = df["right_listing_date"].map(_to_dt)

    df["left_listing_date_days"] = (left_dt - EPOCH).dt.days.astype("Int64")
    df["right_listing_date_days"] = (right_dt - EPOCH).dt.days.astype("Int64")

    df.to_csv(out_file, index=False)
    print(f"{in_file.name}: rimosse {cols_to_drop} -> salvato in {out_file.name}")

if __name__ == "__main__":
    for name in ["train.csv", "test.csv", "val.csv"]:
        post_process_pairs(name)
