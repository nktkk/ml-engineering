import sys
import time
from pathlib import Path

import requests

BASE_URL = (
    "https://huggingface.co/datasets/"
    "attik/Instacart-Market-Basket-Analysis/resolve/main"
)

FILES = {
    "orders.csv": "orders.csv",
    "order_products__prior.csv": "order_products__prior.csv",
    "products.csv": "products.csv",
    "aisles.csv": "aisles.csv",
    # "order_products__train.csv": "order_products__train.csv",
    "departments.csv": "departments.csv",
}

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "instacart"

CHUNK_SIZE = 1024 * 1024
MAX_RETRIES = 3


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing else {}
            mode = "ab" if existing else "wb"

            with requests.get(
                url, headers=headers, stream=True, timeout=(15, 60)
            ) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0)) + existing
                downloaded = existing
                t0 = time.time()

                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded / total * 100
                            speed = (downloaded - existing) / max(
                                time.time() - t0, 1e-6
                            ) / 1e6
                            print(
                                f"\r{dest.name}: {pct:5.1f}% "
                                f"({downloaded/1e6:.0f}/{total/1e6:.0f} MB, "
                                f"{speed:.1f} MB/s)",
                                end="",
                                flush=True,
                            )
            print()
            tmp.rename(dest)
            return
        except (requests.RequestException, OSError) as e:
            print(f"\n{dest.name}: attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 * attempt)


def main() -> None:
    print(f"Downloading {len(FILES)} files to {OUT_DIR}\n")
    for remote_name, local_name in FILES.items():
        dest = OUT_DIR / local_name
        if dest.exists():
            print(f"{local_name}: already exists, skipping")
            continue
        download_file(f"{BASE_URL}/{remote_name}", dest)

    print("\nDone. Files:")
    for p in sorted(OUT_DIR.glob("*.csv")):
        print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
