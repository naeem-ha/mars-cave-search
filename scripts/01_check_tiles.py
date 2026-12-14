"""Gentle integrity check of tiles on the E: SSD: one sequential read per file, checksum against the zip.

For each tile with an unzipped GeoTIFF, reads the GeoTIFF once (64 MB chunks) computing CRC-32 and compares it
with the CRC stored in the zip's central directory (which only needs a few KB read). Watches the Windows log
and stops at the first new USB reset or more than 5 retried operations.
Usage: python -I scripts/01_check_tiles.py --tiles E-124_N-12 E-128_N-16
"""
import argparse
import sys
import time
import zipfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves.common import tile_tif, tile_zip  # noqa: E402
from marscaves.diskwatch import DiskWatch, DriveTrouble  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", nargs="+", required=True)
    args = ap.parse_args()
    watch = DiskWatch(max_retries=5)
    try:
        for name in args.tiles:
            tif, zp = tile_tif(name), tile_zip(name)
            with zipfile.ZipFile(zp) as z:
                info = [i for i in z.infolist() if i.filename.endswith("_Mosaic.tif")][0]
            watch.check(f"before {name}")
            crc, n, t0 = 0, 0, time.time()
            with open(tif, "rb") as f:
                while True:
                    buf = f.read(64 << 20)
                    if not buf:
                        break
                    crc = zlib.crc32(buf, crc)
                    n += len(buf)
                    watch.check(f"reading {name} at {n / 1e9:.2f} GB")
            secs = time.time() - t0
            ok = (crc & 0xFFFFFFFF) == info.CRC and n == info.file_size
            print(f"{name}: {'OK' if ok else 'MISMATCH'} ({n / 1e9:.2f} GB in {secs:.0f}s, {n / secs / 1e6:.0f} MB/s); "
                  f"drive log {watch.last}", flush=True)
    except DriveTrouble as e:
        print(f"STOPPED: {e}", flush=True)
        sys.exit(2)
    except OSError as e:
        print(f"READ ERROR: {e}; drive log {watch.check('after read error') if False else watch.last}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
