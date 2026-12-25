"""Download the 3 public Kaggle datasets locally into ./data/ for offline execution."""
import os
import zipfile
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DATASETS = [
    ("bolongv/stock-prices-vn30-index-vietnam-82025", DATA_DIR / "vn30"),
    ("keithvo/vnstockdata", DATA_DIR / "vnstock"),
    ("novandraanugrah/bitcoin-historical-datasets-2018-2024", DATA_DIR / "btc"),
]


def main() -> None:
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}

    for slug, out_dir in DATASETS:
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / "dataset.zip"
        url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
        print(f"Downloading {slug} -> {out_dir} ...")
        with requests.get(url, headers=headers, stream=True, timeout=180) as r:
            r.raise_for_status()
            total = 0
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
                        total += len(chunk)
        print(f"  Downloaded {total / (1024 * 1024):.2f} MB. Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        zip_path.unlink()
        print("  Done.")


if __name__ == "__main__":
    main()
