from pathlib import Path
import shutil
import kagglehub

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "creditcard_fraud"
OUT_FILE = OUT_DIR / "creditcard.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

if not OUT_FILE.exists():
    path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")

    shutil.copy2(Path(path) / "creditcard.csv", OUT_FILE)

    print(f"Dataset downloaded: {OUT_FILE}")
else:
    print(f"Dataset already exists: {OUT_FILE}")