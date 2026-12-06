"""Download the Kaggle food dataset and extract the ten classes used here.

    python -m food_cnn.download                      # download (about 1.8 GB) and extract
    python -m food_cnn.download --zip archive.zip    # extract from a zip you already have

The zip holds 34 food categories in a folder called "Food Classification dataset".
Only the ten categories of the multiclass task are extracted (the binary task uses two of
them), into data/raw/food/<class>/. The zip is deleted afterwards unless --keep-zip is set.
"""

from __future__ import annotations

import argparse
import shutil
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

from .config import DATA_DIR, DATASET_URL, MULTICLASS_CLASSES

ZIP_ROOT = "Food Classification dataset"


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:  # pragma: no cover
        return ssl.create_default_context()


def download_zip(dest: Path, url: str = DATASET_URL) -> Path:
    """Stream the dataset zip to `dest`, printing progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "food-cnn"})
    with urllib.request.urlopen(request, context=_ssl_context()) as response, open(dest, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    return dest


def extract_classes(zip_path: Path, out_dir: Path = DATA_DIR,
                    classes: tuple[str, ...] = MULTICLASS_CLASSES) -> dict[str, int]:
    """Extract `classes` from the zip into out_dir/<class>/. Returns images per class."""
    counts = {c: 0 for c in classes}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if info.is_dir() or len(parts) != 3 or parts[0] != ZIP_ROOT or parts[1] not in counts:
                continue
            target = out_dir / parts[1] / parts[2]
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[parts[1]] += 1
    missing = [c for c, n in counts.items() if n == 0]
    if missing:
        raise RuntimeError(f"classes not found in {zip_path}: {missing}")
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, help="use this zip instead of downloading")
    parser.add_argument("--out", type=Path, default=DATA_DIR, help="where to extract (default: data/raw/food)")
    parser.add_argument("--keep-zip", action="store_true", help="keep the downloaded zip")
    args = parser.parse_args(argv)

    zip_path = args.zip
    downloaded = False
    if zip_path is None:
        zip_path = args.out.parent / "food-image-classification-dataset.zip"
        print(f"Downloading {DATASET_URL}")
        download_zip(zip_path)
        downloaded = True

    counts = extract_classes(zip_path, args.out)
    for name, n in counts.items():
        print(f"{n:6d}  {name}")
    print(f"{sum(counts.values()):6d}  images in {args.out}")

    if downloaded and not args.keep_zip:
        zip_path.unlink()


if __name__ == "__main__":
    main()
