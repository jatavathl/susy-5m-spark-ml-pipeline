import os
import urllib.request
from pathlib import Path

SUSY_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00279/SUSY.csv.gz"

def download(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[OK] Already exists: {out_path} ({out_path.stat().st_size / (1024**2):.2f} MB)")
        return

    print(f"[INFO] Downloading:\n  {url}\n  -> {out_path}")
    urllib.request.urlretrieve(url, out_path) 
    size_mb = out_path.stat().st_size / (1024**2)
    print(f"[DONE] Downloaded {size_mb:.2f} MB")

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    out_file = project_root / "data" / "raw" / "SUSY.csv.gz"
    download(SUSY_URL, out_file)
