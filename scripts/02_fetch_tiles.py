"""Download the cave catalog (to D:). CTX tiles are downloaded on demand by 03_proposals.py, one at a time.

Usage: python -I scripts/02_fetch_tiles.py
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves.common import CATALOG_URL, WORKROOT  # noqa: E402
from marscaves.fetch import download  # noqa: E402


def main():
    d = WORKROOT / "catalog"
    d.mkdir(parents=True, exist_ok=True)
    z = d / "mars_cave_catalog.zip"
    size, _ = download(CATALOG_URL, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(d / "extracted")
    print(f"catalog: {size / 1e6:.2f} MB -> {d / 'extracted'}")


if __name__ == "__main__":
    main()
