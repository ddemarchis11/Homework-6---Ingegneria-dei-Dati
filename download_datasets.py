import shutil
from pathlib import Path
import kagglehub

def download_into(dataset_slug: str, out_dir: Path) -> Path:
    src = Path(kagglehub.dataset_download(dataset_slug))

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, out_dir, dirs_exist_ok=True)

    return out_dir

if __name__ == "__main__":
    base = Path.cwd() / "datasets"

    dst1 = download_into(
        "austinreese/craigslist-carstrucks-data",
        base / "craigslist-carstrucks-data"
    )
    print("Dataset 1 copiato in:", dst1)

    dst2 = download_into(
        "ananaymital/us-used-cars-dataset",
        base / "us-used-cars-dataset"
    )
    print("Dataset 2 copiato in:", dst2)
