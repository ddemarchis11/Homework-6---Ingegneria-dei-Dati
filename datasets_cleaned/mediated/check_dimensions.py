import csv

EXPECTED = {
    "d1_rows": 264_574,
    "d2_mapped_after_vin_filter": 3_961,
}

OUTPUT_CSV = "../mediated_dataset.csv"

def main():
    d1_count = 0
    d2_count = 0
    total = 0

    d1_vins = set()
    d2_vins = [] 

    with open(OUTPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "source_dataset" not in reader.fieldnames:
            raise ValueError("Nel CSV manca la colonna 'source_dataset'")
        if "vin" not in reader.fieldnames:
            raise ValueError("Nel CSV manca la colonna 'vin'")

        for row in reader:
            total += 1
            src = (row.get("source_dataset") or "").strip()
            vin = (row.get("vin") or "").strip()

            if src == "D1":
                d1_count += 1
                if vin:
                    d1_vins.add(vin)
            elif src == "D2":
                d2_count += 1
                d2_vins.append(vin)
            else:
                raise AssertionError(f"source_dataset inatteso: {src!r}")

    assert d1_count == EXPECTED["d1_rows"], (
        f"D1 count mismatch: got {d1_count}, expected {EXPECTED['d1_rows']}"
    )
    assert d2_count == EXPECTED["d2_mapped_after_vin_filter"], (
        f"D2 count mismatch: got {d2_count}, expected {EXPECTED['d2_mapped_after_vin_filter']}"
    )
    assert total == (EXPECTED["d1_rows"] + EXPECTED["d2_mapped_after_vin_filter"]), (
        f"Total mismatch: got {total}, expected {EXPECTED['d1_rows'] + EXPECTED['d2_mapped_after_vin_filter']}"
    )

    bad = [v for v in d2_vins if (not v) or (v not in d1_vins)]
    assert not bad, (
        f"Trovati {len(bad)} record D2 con VIN vuoto o non presente in D1. "
        f"Esempi: {bad[:10]}"
    )

    print(f"Total: {total:,}")
    print(f"D1: {d1_count:,} (unique VINs: {len(d1_vins):,})")
    print(f"D2: {d2_count:,} (all VINs ⊆ D1 VINs)")

if __name__ == "__main__":
    main()