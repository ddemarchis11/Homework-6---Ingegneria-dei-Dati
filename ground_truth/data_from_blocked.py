import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple

RANDOM_SEED = 42
BLOCKED_ROOT = Path("blocked_sets")
STRATEGIES = ["brand_year", "brand_fuel_transmission_year"]
GT_ROOT = Path("final_splits")
SPLITS = ["train", "val", "test"]
NEG_POS_RATIO = 3
MAX_NEG_WHEN_NO_POS = 50_000
OUTPUT_ROOT = Path("blocked_labeled_sets")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

def canonical_pair_key(id_a: str, id_b: str) -> Tuple[str, str]:
    return (id_a, id_b) if id_a <= id_b else (id_b, id_a)

def reconstruct_record_pool_from_pairs(pairs_df: pd.DataFrame) -> pd.DataFrame:
    left_cols = [c for c in pairs_df.columns if c.startswith("left_")]
    right_cols = [c for c in pairs_df.columns if c.startswith("right_")]
    
    rename_left = {c: c.replace("left_", "") for c in left_cols}
    rename_right = {c: c.replace("right_", "") for c in right_cols}
    
    df_left = pairs_df[left_cols].rename(columns=rename_left)
    df_right = pairs_df[right_cols].rename(columns=rename_right)
    
    pool = pd.concat([df_left, df_right], ignore_index=True)

    def first_non_null(s: pd.Series):
        nn = s.dropna()
        return nn.iloc[0] if len(nn) else np.nan

    if "id" not in pool.columns:
        raise ValueError("Impossibile ricostruire il pool: manca la colonna 'id' dopo il rename.")
        
    pool = pool.groupby("id", as_index=False).agg(first_non_null)
    return pool

def load_gt_split(split_name: str) -> Tuple[pd.DataFrame, pd.DataFrame, set]:
    gt_path = GT_ROOT / f"{split_name}.csv"
    if not gt_path.exists():
        raise FileNotFoundError(f"Missing GT split file: {gt_path}")
    
    gt = pd.read_csv(gt_path, low_memory=False)
    
    gt["left_id"] = gt["left_id"].astype(str)
    gt["right_id"] = gt["right_id"].astype(str)
    
    record_pool = reconstruct_record_pool_from_pairs(gt)
    
    gt_neg_set = set()
    if "label" in gt.columns:
        gt_neg = gt[gt["label"] == 0][["left_id", "right_id"]]
        for a, b in gt_neg.itertuples(index=False, name=None):
            gt_neg_set.add(canonical_pair_key(str(a), str(b)))
            
    return gt, record_pool, gt_neg_set

def label_and_balance_candidates(
    cand_df: pd.DataFrame,
    record_pool: pd.DataFrame,
    gt_neg_pairs_set: set,
    neg_pos_ratio: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    cand_df["left_id"] = cand_df["left_id"].astype(str)
    cand_df["right_id"] = cand_df["right_id"].astype(str)
    cand_df = cand_df.drop_duplicates(subset=["left_id", "right_id"]).copy()

    left_records = record_pool.add_prefix("left_")
    right_records = record_pool.add_prefix("right_") 
    
    enriched = cand_df.merge(left_records, on="left_id", how="left") \
                      .merge(right_records, on="right_id", how="left")

    if "left_vin" not in enriched.columns:
        enriched["left_vin"] = np.nan
    if "right_vin" not in enriched.columns:
        enriched["right_vin"] = np.nan

    mask_labelable = enriched["left_vin"].notna() & enriched["right_vin"].notna()
    enriched = enriched[mask_labelable].copy()

    enriched["label"] = (enriched["left_vin"].astype(str) == enriched["right_vin"].astype(str)).astype(int)

    enriched["_canon"] = enriched.apply(lambda r: canonical_pair_key(r["left_id"], r["right_id"]), axis=1)
    enriched["neg_in_gt"] = enriched["_canon"].isin(gt_neg_pairs_set) & (enriched["label"] == 0)

    pos = enriched[enriched["label"] == 1].copy()
    neg = enriched[enriched["label"] == 0].copy()

    n_pos = len(pos)
    if n_pos == 0:
        n_keep = min(len(neg), MAX_NEG_WHEN_NO_POS)
        if n_keep == 0:
            out = enriched.iloc[0:0].copy()
            return out.drop(columns=["_canon"], errors="ignore")
        keep_idx = rng.choice(neg.index.to_numpy(), size=n_keep, replace=False)
        out = neg.loc[keep_idx].copy()
        return out.drop(columns=["_canon"], errors="ignore")

    target_neg = min(neg_pos_ratio * n_pos, len(neg))

    neg_gt = neg[neg["neg_in_gt"]].copy()
    neg_other = neg[~neg["neg_in_gt"]].copy()

    parts = []
    if len(neg_gt) >= target_neg:
        chosen_idx = rng.choice(neg_gt.index.to_numpy(), size=target_neg, replace=False)
        parts.append(neg_gt.loc[chosen_idx])
    else:
        parts.append(neg_gt)
        remaining = target_neg - len(neg_gt)
        if remaining > 0 and len(neg_other) > 0:
            remaining = min(remaining, len(neg_other))
            chosen_idx = rng.choice(neg_other.index.to_numpy(), size=remaining, replace=False)
            parts.append(neg_other.loc[chosen_idx])

    chosen_neg = pd.concat(parts, axis=0) if parts else neg.iloc[0:0].copy()
    out = pd.concat([pos, chosen_neg], axis=0, ignore_index=True)
    out = out.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
    out = out.drop(columns=["_canon"], errors="ignore")
    return out

def main():
    rng = np.random.default_rng(RANDOM_SEED)
    gt_cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, set]] = {}
    
    print("Loading Ground Truth splits...")
    for split in SPLITS:
        gt_pairs, record_pool, gt_neg_set = load_gt_split(split)
        gt_cache[split] = (gt_pairs, record_pool, gt_neg_set)

    for strategy in STRATEGIES:
        strat_dir = BLOCKED_ROOT / strategy
        if not strat_dir.exists():
            continue

        out_dir = OUTPUT_ROOT / strategy
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nProcessing strategy: {strategy}")

        for split in SPLITS:
            cand_path = strat_dir / f"{split}.csv"
            if not cand_path.exists():
                continue

            cand = pd.read_csv(cand_path, low_memory=False)
            
            if "left_id" not in cand.columns or "right_id" not in cand.columns:
                print(f"[SKIP] {cand_path} missing left_id/right_id")
                continue
            
            cand = cand[["left_id", "right_id"]].copy()

            _, record_pool, gt_neg_set = gt_cache[split]
            labeled = label_and_balance_candidates(
                cand_df=cand,
                record_pool=record_pool,
                gt_neg_pairs_set=gt_neg_set,
                neg_pos_ratio=NEG_POS_RATIO,
                rng=rng,
            )

            cols_priority = ["left_id", "right_id", "label", "left_vin", "right_vin"]
            left_cols = sorted([c for c in labeled.columns if c.startswith("left_") and c not in {"left_id", "left_vin"}])
            right_cols = sorted([c for c in labeled.columns if c.startswith("right_") and c not in {"right_id", "right_vin"}])
            tail = ["neg_in_gt"]

            final_cols = [c for c in cols_priority if c in labeled.columns] + left_cols + right_cols + [c for c in tail if c in labeled.columns]
            labeled = labeled[final_cols]

            out_path = out_dir / f"{split}.csv"
            labeled.to_csv(out_path, index=False)
            print(f"   [OK] {split}: {len(labeled)} pairs saved.")

if __name__ == "__main__":
    main()