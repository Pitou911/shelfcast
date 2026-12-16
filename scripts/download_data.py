"""Download the Favorita 'Store Sales - Time Series Forecasting' data from Kaggle.

One-time setup:
  1. Create a Kaggle account, then go to kaggle.com -> Settings -> API -> "Create New Token".
     Save the downloaded kaggle.json to %USERPROFILE%\\.kaggle\\kaggle.json
  2. Open https://www.kaggle.com/competitions/store-sales-time-series-forecasting
     and click "Join Competition" to accept the rules (otherwise the download returns 403).
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
COMPETITION = "store-sales-time-series-forecasting"

RAW.mkdir(parents=True, exist_ok=True)
kaggle = shutil.which("kaggle", path=str(Path(sys.executable).parent)) or shutil.which("kaggle") or "kaggle"
subprocess.run([kaggle, "competitions", "download", "-c", COMPETITION, "-p", str(RAW)], check=True)
with zipfile.ZipFile(RAW / f"{COMPETITION}.zip") as z:
    z.extractall(RAW)
print("Files in", RAW, ":", sorted(p.name for p in RAW.glob("*.csv")))