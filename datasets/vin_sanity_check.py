import pandas as pd
import json
import re
from vin_config import INVALID_IOQ, VIN_TRANSLIT, VIN_WEIGHTS, CONFIGS

IOQ_MAP = str.maketrans({"I": "1", "O": "0", "Q": "0"})


def normalize_vin(raw) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    v = str(raw).strip().upper()
    v = re.sub(r"[\s\-_/\.]", "", v)
    if v in ("", "NONE", "NAN", "NULL"):
        return None
    return v


def compute_check_digit(vin: str) -> str | None:
    if len(vin) != 17:
        return None
    total = 0
    for i, ch in enumerate(vin):
        if ch not in VIN_TRANSLIT:
            return None
        total += VIN_TRANSLIT[ch] * VIN_WEIGHTS[i]
    r = total % 11
    return "X" if r == 10 else str(r)


def is_valid_checksum(v: str) -> bool:
    if len(v) != 17:
        return False
    expected = compute_check_digit(v)
    return expected is not None and v[8] == expected


def is_junk_simple(v: str) -> str | None:
    if len(set(v)) <= 3:
        return f"junk_low_entropy_{len(set(v))}_unique"

    if re.fullmatch(r"\d+", v):
        return "junk_only_digits"
    if re.fullmatch(r"[A-Z]+", v):
        return "junk_only_letters"

    if "XXX" in v:
        return "junk_contains_XXX"

    if v.startswith("000"):
        return "junk_wmi_000"
    if "000000" in v:
        return "junk_contains_000000"

    return None


def process_dataset_unified(config):
    print(f"\n{'='*60}")
    print(f"ELABORAZIONE COMPLETA: {config.name.upper()}")
    print(f"{'='*60}")

    config.json_dir.mkdir(parents=True, exist_ok=True)

    col_map = {
        "craigslist": {"id": "id", "year": "year"},
        "us_used_cars": {"id": "Unnamed: 0", "year": "year"},
    }
    my_cols = col_map.get(config.name, {"id": "id", "year": "year"})

    f_repaired = config.json_dir / f"{config.name}_valid_repaired.jsonl"
    f_ambig    = config.json_dir / f"{config.name}_ambiguous.jsonl"
    f_drop     = config.json_dir / f"{config.name}_dropped.jsonl"
    f_legacy   = config.json_dir / f"{config.name}_legacy.jsonl"

    stats = {"repaired": 0, "ambiguous": 0, "dropped": 0, "legacy": 0}

    print("1. Costruzione Whitelist VIN validi...")
    whitelist = set()
    try:
        df_raw = pd.read_csv(config.raw_csv, usecols=[config.csv_vin_col], low_memory=False)
        df_raw = df_raw[df_raw[config.csv_vin_col].notna()]

        for raw in df_raw[config.csv_vin_col]:
            v = normalize_vin(raw)
            if not v:
                continue
            if is_junk_simple(v):
                continue
            if len(v) == 17 and not any(c in INVALID_IOQ for c in v) and is_valid_checksum(v):
                whitelist.add(v)

        print(f"   -> Whitelist: {len(whitelist):,} VIN sicuri.")
    except Exception as e:
        print(f"   [ERROR] Lettura CSV fallita: {e}")
        return

    print("2. Analisi, Correzione e Smistamento...")

    with open(f_repaired, "w", encoding="utf-8") as out_repaired, \
         open(f_ambig, "w", encoding="utf-8") as out_ambig, \
         open(f_drop, "w", encoding="utf-8") as out_drop, \
         open(f_legacy, "w", encoding="utf-8") as out_legacy:

        df_iter = pd.read_csv(config.raw_csv, low_memory=False)
        df_iter = df_iter[df_iter[config.csv_vin_col].notna()]

        if my_cols["id"] not in df_iter.columns:
            df_iter["_gen_id"] = df_iter.index
            id_col_name = "_gen_id"
        else:
            id_col_name = my_cols["id"]

        for _, row in df_iter.iterrows():
            row_id = row[id_col_name]
            raw_vin = row[config.csv_vin_col]

            try:
                raw_year = float(row[my_cols["year"]])
                year = int(raw_year) if not pd.isna(raw_year) else None
            except Exception:
                year = None

            vin = normalize_vin(raw_vin)
            if not vin:
                continue

            junk_reason = is_junk_simple(vin)
            if junk_reason:
                out_drop.write(json.dumps({
                    "id": row_id,
                    "original": vin,
                    "year": year,
                    "reason": junk_reason,
                    "status": "dropped",
                }) + "\n")
                stats["dropped"] += 1
                continue

            if year is not None and year < 1981:
                out_legacy.write(json.dumps({
                    "id": row_id,
                    "vin": vin,
                    "year": year,
                    "status": "legacy",
                }) + "\n")
                stats["legacy"] += 1
                continue

            if len(vin) == 17:
                if any(c in INVALID_IOQ for c in vin):
                    candidate = vin.translate(IOQ_MAP)
                    if candidate in whitelist:
                        out_repaired.write(json.dumps({
                            "id": row_id,
                            "vin": candidate,
                            "original": vin,
                            "method": "ioq_whitelist_match",
                            "status": "repaired",
                        }) + "\n")
                        stats["repaired"] += 1
                    else:
                        out_drop.write(json.dumps({
                            "id": row_id,
                            "original": vin,
                            "year": year,
                            "reason": "contains_IOQ_no_match",
                            "status": "dropped",
                        }) + "\n")
                        stats["dropped"] += 1
                    continue

                expected = compute_check_digit(vin)
                if expected is None:
                    out_drop.write(json.dumps({
                        "id": row_id,
                        "original": vin,
                        "year": year,
                        "reason": "checksum_uncomputable",
                        "status": "dropped",
                    }) + "\n")
                    stats["dropped"] += 1
                    continue

                if vin[8] != expected:
                    corrected = vin[:8] + expected + vin[9:]
                    out_repaired.write(json.dumps({
                        "id": row_id,
                        "vin": corrected,
                        "original": vin,
                        "method": "checksum_fix",
                        "status": "repaired",
                    }) + "\n")
                    stats["repaired"] += 1

            elif len(vin) > 17:
                out_ambig.write(json.dumps({
                    "id": row_id,
                    "original": vin,
                    "year": year,
                    "reason": f"too_long_{len(vin)}",
                    "status": "ambiguous",
                }) + "\n")
                stats["ambiguous"] += 1

            else:
                if year is not None and year >= 1981:
                    if len(vin) in (15, 16):
                        out_ambig.write(json.dumps({
                            "id": row_id,
                            "original": vin,
                            "year": year,
                            "reason": f"short_possible_typo_{len(vin)}",
                            "status": "ambiguous",
                        }) + "\n")
                        stats["ambiguous"] += 1
                    else:
                        out_drop.write(json.dumps({
                            "id": row_id,
                            "original": vin,
                            "year": year,
                            "reason": f"short_vin_modern_{len(vin)}",
                            "status": "dropped",
                        }) + "\n")
                        stats["dropped"] += 1
                else:
                    out_ambig.write(json.dumps({
                        "id": row_id,
                        "original": vin,
                        "year": year,
                        "reason": f"short_vin_unknown_year_{len(vin)}",
                        "status": "ambiguous",
                    }) + "\n")
                    stats["ambiguous"] += 1

    print("-" * 30)
    print("RISULTATI FINALI:")
    print(f" -> Repaired (modificati): {stats['repaired']:,}")
    print(f" -> Dropped:              {stats['dropped']:,}")
    print(f" -> Ambiguous:            {stats['ambiguous']:,}")
    print(f" -> Legacy (<1981):       {stats['legacy']:,}")
    print(f"\nFile salvati in: {config.json_dir}")


if __name__ == "__main__":
    for dataset_name, config in CONFIGS.items():
        process_dataset_unified(config)