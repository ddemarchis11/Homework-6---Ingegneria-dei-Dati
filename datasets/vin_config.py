from __future__ import annotations

from pathlib import Path

INVALID_IOQ = frozenset("IOQ")
VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)
VIN_TRANSLIT = {str(i): i for i in range(10)}
VIN_TRANSLIT.update({
    "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8,
    "J": 1, "K": 2, "L": 3, "M": 4, "N": 5, "P": 7, "R": 9,
    "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9,
})

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    raw_csv: Path
    json_dir: Path
    csv_vin_col: str
    csv_id_col: str | None = None
    csv_year_col: str | None = None

    @property
    def out_repaired(self) -> Path:
        return self.json_dir / f"{self.name}_valid_repaired.jsonl"

    @property
    def out_drop(self) -> Path:
        return self.json_dir / f"{self.name}_dropped.jsonl"

    @property
    def out_ambiguous(self) -> Path:
        return self.json_dir / f"{self.name}_ambiguous.jsonl"

    @property
    def out_legacy(self) -> Path:
        return self.json_dir / f"{self.name}_legacy.jsonl"

CONFIGS: dict[str, DatasetConfig] = {
    "craigslist": DatasetConfig(
        name="craigslist",
        raw_csv=Path("craigslist-carstrucks-data/vehicles.csv"),
        json_dir=Path("vin_json/craigslist"),
        csv_vin_col="VIN",
        csv_id_col="id",
        csv_year_col="year",
    ),

    "us_used_cars": DatasetConfig(
        name="us_used_cars",
        raw_csv=Path("us-used-cars-dataset/used_cars_data.csv"),
        json_dir=Path("vin_json/us_used_cars"),
        csv_vin_col="vin",
        csv_id_col="Unnamed: 0",
        csv_year_col="year",
    ),
}
