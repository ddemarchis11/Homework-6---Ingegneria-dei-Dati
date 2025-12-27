import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Set


def record_id(rec: Dict[str, Any]) -> str:
    return str(rec.get('id'))


def read_records_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def write_pairs_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)

    fieldnames = ["left_id", "right_id", "strategy", "block_key"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def percentile_from_counts(values: List[int], p: float) -> int:
    if not values:
        return 0
    values_sorted = sorted(values)
    idx = int(round((len(values_sorted) - 1) * p))
    return values_sorted[idx]


def parse_year(x: Any) -> Optional[int]:
    if x is None:
        return None
    s = str(x)
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return int(float(s))
        except Exception:
            return None


def year_bucket_str(year: Optional[int], bucket_size: int) -> Optional[str]:
    if year is None:
        return None
    start = (year // bucket_size) * bucket_size
    end = start + bucket_size - 1
    return f"{start}-{end}"


def blocking_key(
    rec: Dict[str, Any],
    fields: Tuple[str, ...],
    *,
    year_bucket_size: int
) -> Optional[Tuple[str, ...]]:
    vals: List[str] = []
    for f in fields:
        if f == "year_bucket":
            y = parse_year(rec.get("year"))
            yb = year_bucket_str(y, year_bucket_size)
            if yb is None:
                return None
            vals.append(yb)
            continue

        v = rec.get(f)
        if v is None:
            return None
        sv = str(v)
        if sv == "":
            return None
        vals.append(sv)

    return tuple(vals)


def generate_candidate_pairs(
    records: List[Dict[str, Any]],
    strategies_in_or: List[Tuple[str, ...]],
    *,
    cross_source_only: bool = False,
    max_block_size: Optional[int] = None,
    year_bucket_size: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:

    rid_to_rec: Dict[str, Dict[str, Any]] = {}
    rid_to_ds: Dict[str, str] = {}
    
    for r in records:
        rid = record_id(r)
        # Se l'ID è vuoto o None, saltiamo il record per sicurezza
        if not rid or rid == "None": 
            continue
            
        rid_to_rec[rid] = r
        # Fallback se source_dataset non esiste: usiamo "default"
        rid_to_ds[rid] = str(r.get("source_dataset", "default"))

    stats: Dict[str, Any] = {
        "n_records": len(rid_to_rec),
        "strategies": [list(s) for s in strategies_in_or],
        "cross_source_only": cross_source_only,
        "max_block_size": max_block_size,
        "year_bucket_size": year_bucket_size,
        "per_strategy": {},
    }

    all_pairs: Set[Tuple[str, str]] = set()
    pair_meta: Dict[Tuple[str, str], Tuple[str, str]] = {}

    for strat in strategies_in_or:
        buckets: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
        missing = 0

        for r in rid_to_rec.values():
            k = blocking_key(r, strat, year_bucket_size=year_bucket_size)
            if k is None:
                missing += 1
                continue
            buckets[k].append(record_id(r))

        block_sizes = [len(v) for v in buckets.values()]
        n_blocks = len(block_sizes)
        total_pairs_this_strat = 0
        skipped_big_blocks = 0

        for k, ids in buckets.items():
            if len(ids) < 2:
                continue

            if max_block_size is not None and len(ids) > max_block_size:
                skipped_big_blocks += 1
                continue

            ids_sorted = sorted(ids)
            for i in range(len(ids_sorted)):
                for j in range(i + 1, len(ids_sorted)):
                    a = ids_sorted[i]
                    b = ids_sorted[j]

                    if cross_source_only and rid_to_ds[a] == rid_to_ds[b]:
                        continue

                    key_pair = (a, b)
                    if key_pair not in all_pairs:
                        all_pairs.add(key_pair)
                        pair_meta[key_pair] = ("+".join(strat), "|".join(k))
                    total_pairs_this_strat += 1

        stats["per_strategy"]["+".join(strat)] = {
            "n_blocks": n_blocks,
            "records_missing_key": missing,
            "block_size_min": min(block_sizes) if block_sizes else 0,
            "block_size_p50": percentile_from_counts(block_sizes, 0.50),
            "block_size_p90": percentile_from_counts(block_sizes, 0.90),
            "block_size_p99": percentile_from_counts(block_sizes, 0.99),
            "block_size_max": max(block_sizes) if block_sizes else 0,
            "skipped_big_blocks": skipped_big_blocks,
            "pairs_generated_including_dupes": total_pairs_this_strat,
        }

    rows: List[Dict[str, Any]] = []
    for (a, b) in sorted(all_pairs):
        strat, bkey = pair_meta[(a, b)]
        # --- MODIFICA 3: Usiamo chiavi coerenti con write_pairs_csv (left_id/right_id) ---
        rows.append({"left_id": a, "right_id": b, "strategy": strat, "block_key": bkey})

    stats["n_candidate_pairs"] = len(rows)
    return rows, stats


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default="final_splits/single_sets")
    ap.add_argument("--output_dir", type=str, default="blocked_sets")
    ap.add_argument("--files", nargs="*", default=["train.csv", "val.csv", "test.csv"])
    ap.add_argument("--cross_source_only", action="store_true")
    ap.add_argument("--max_block_size", type=int, default=None)
    ap.add_argument("--year_bucket_size", type=int, default=2, help="es. 2 => 2018-2019, 5 => 2020-2024")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_base = Path(args.output_dir)

    complex_strategies = [
        ("brand_year", [("brand", "year_bucket")]),
        ("brand_fuel_transmission_year", [("brand", "fuel", "transmission", "year_bucket")]),
        ("union_block", [
            ("brand", "year_bucket"),
            ("year_bucket", "fuel", "transmission"),
            ("brand", "fuel", "transmission"),
        ]),
    ]

    for strat_name, field_groups_in_or in complex_strategies:
        out_dir = output_base / strat_name
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n--- Strategy: {strat_name} ---")
        all_stats = {
            "strategy": strat_name,
            "field_groups_in_or": [list(s) for s in field_groups_in_or],
            "year_bucket_size": args.year_bucket_size,
            "splits": {},
        }

        for fname in args.files:
            in_path = input_dir / fname
            if not in_path.exists():
                print(f"[WARN] File not found: {in_path}")
                continue

            records = read_records_csv(in_path)

            pairs_rows, stats = generate_candidate_pairs(
                records,
                field_groups_in_or,
                cross_source_only=args.cross_source_only,
                max_block_size=args.max_block_size,
                year_bucket_size=args.year_bucket_size,
            )

            out_pairs = out_dir / fname
            write_pairs_csv(out_pairs, pairs_rows)

            all_stats["splits"][fname] = stats
            print(f"[OK] {fname}: records={stats['n_records']} pairs={stats['n_candidate_pairs']} -> {out_pairs.name}")

        save_json(out_dir / "stats.json", all_stats)
        print(f"[STATS] Saved to {out_dir / 'stats.json'}")


if __name__ == "__main__":
    main()