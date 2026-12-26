"""Run stage 1 (dark-pit proposals) over the region's CTX tiles, keeping the E: SSD to one I/O stream.

- Tiles already on E: are processed first, read once top to bottom (GeoTIFF if unzipped, else the zip).
- Meanwhile a downloader thread fetches the missing tiles, one at a time, into a staging folder on C:.
  Each staged tile is processed from C:, then moved to E: in one sequential write.
- Features are computed from memory in a small worker pool; outputs (props.csv, crops.u8, meta.json) go to
  the work folder on C:.
- The Windows System log is checked while reading or writing E:; the run stops at the first new USB reset,
  any hard disk error, or more than 5 retried operations.

Usage: python -I scripts/03_proposals.py --region arsia [--tiles ...] [--workers 3] [--redo]
"""
import argparse
import json
import math
import queue
import shutil
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves import detect  # noqa: E402
from marscaves.common import (MARS_R, TILE_URL, WORK, WORKROOT, ground_share, load_catalog, load_region,  # noqa: E402
                              tile_tif, tile_vsizip, tile_zip)
from marscaves.diskwatch import DiskWatch, DriveTrouble  # noqa: E402
from marscaves.fetch import download  # noqa: E402

STAGE = WORKROOT / "incoming"


def process_tile(name, src, out_dir: Path, pool, on_chunk=None):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, n_valid, n_crops = [], 0, 0
    cut = {"props_cut": 0, "blocks_props_capped": 0, "crops_cut": 0, "blocks_crops_capped": 0}
    with rasterio.open(src) as ds, open(out_dir / "crops.u8", "wb") as fcrops:
        T, W, H = ds.transform, ds.width, ds.height
        for r0, buf_r0, buf in detect.iter_bands(ds, on_chunk=on_chunk):
            jobs = []
            for c0 in range(0, W, detect.BLOCK):
                cc0, cc1 = max(c0 - detect.MARGIN, 0), min(c0 + detect.BLOCK + detect.MARGIN, W)
                jobs.append((np.ascontiguousarray(buf[:, cc0:cc1]), buf_r0, cc0, r0, c0))
            for df, nv, n_cut in pool.imap(detect.block_features, jobs):
                n_valid += nv
                cut["props_cut"] += n_cut
                cut["blocks_props_capped"] += int(n_cut > 0)
                if df is None:
                    continue
                rule = detect.crop_rule(df)
                want = detect.top_by_ztex(df, rule, detect.MAX_CROPS_BLOCK)
                cut["crops_cut"] += int(rule.sum() - want.sum())
                cut["blocks_crops_capped"] += int(rule.sum() > want.sum())
                df["crop_idx"] = -1
                if want.any():
                    patches = detect.cut_crops(buf, buf_r0, df.row.values[want], df.col.values[want])
                    df.loc[want, "crop_idx"] = np.arange(n_crops, n_crops + len(patches))
                    n_crops += len(patches)
                    fcrops.write(patches.tobytes())
                frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["lon"] = np.degrees((T.c + (df.col + 0.5) * T.a) / MARS_R)  # planetocentric, like the catalog
    df["lat"] = np.degrees((T.f + (df.row + 0.5) * T.e) / MARS_R)
    df.to_csv(out_dir / "props.csv", index=False, float_format="%.5f")
    south, north = math.degrees((T.f + T.e * H) / MARS_R), math.degrees(T.f / MARS_R)
    map_km2 = n_valid * abs(T.a * T.e) / 1e6
    meta = {"tile": name, "source": str(src), "map_km2": map_km2, "ground_km2": map_km2 * ground_share(south, north), "n_props": len(df),
            "n_crops": n_crops, "crop_shape": [detect.CROP, detect.CROP], "seconds": round(time.time() - t0, 1),
            **cut, "transform": list(T)[:6], "params": detect.PARAMS}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def copy_to_e(src: Path, dest: Path, watch: DiskWatch, chunk=64 << 20):
    """One sequential write to E:, watched; the staged copy on C: is removed only after sizes match."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".copying")
    with open(src, "rb") as fi, open(part, "wb") as fo:
        while True:
            buf = fi.read(chunk)
            if not buf:
                break
            fo.write(buf)
            watch.check(f"writing {dest.name}")
    if part.stat().st_size != src.stat().st_size:
        raise IOError(f"copy of {src.name} to E: is incomplete")
    part.rename(dest)
    src.unlink()


def downloader(names, q, stop, slots):
    """Fetch tiles one at a time into STAGE. slots caps how many staged tiles sit on C: (the main loop
    releases a slot once a staged tile has been processed and moved to E:)."""
    STAGE.mkdir(parents=True, exist_ok=True)
    for name in names:
        slots.acquire()
        if stop.is_set():
            break
        dest = STAGE / tile_zip(name).name
        try:
            if shutil.disk_usage(STAGE).free < 8e9:
                raise IOError("less than 8 GB free on C:, not downloading")
            size, secs = download(TILE_URL.format(name=name), dest)
            print(f"{name}: downloaded {size / 1e9:.2f} GB in {secs:.0f}s", flush=True)
            q.put((name, dest))
        except Exception as e:  # noqa: BLE001
            slots.release()
            q.put((name, e))
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--tiles", nargs="*")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    reg = load_region(args.region)
    cat = load_catalog()
    counts = {t["name"]: int(((cat.lon >= t["lon0"]) & (cat.lon < t["lon0"] + 4) & (cat.lat >= t["lat0"]) &
                              (cat.lat < t["lat0"] + 4)).sum()) for t in reg["tiles"]}
    names = args.tiles or sorted(counts, key=lambda n: -counts[n])
    todo = [n for n in names if args.redo or not (WORK / n / "meta.json").exists()]
    on_e = [n for n in todo if tile_tif(n).exists() or tile_zip(n).exists()]
    to_get = [n for n in todo if n not in on_e]
    watch = DiskWatch(max_retries=5)
    print(f"{len(todo)} tiles to process ({len(on_e)} on E:, {len(to_get)} to download); "
          f"watching the E: drive log from {watch.t0:%H:%M:%S} UTC", flush=True)
    q, stop, slots = queue.Queue(), threading.Event(), threading.Semaphore(2)
    th = threading.Thread(target=downloader, args=(to_get, q, stop, slots), daemon=True)
    th.start()
    e_check = lambda row: watch.check(f"reading row {row}")  # noqa: E731
    try:
        with Pool(args.workers) as pool:
            for name in on_e:
                src = str(tile_tif(name)) if tile_tif(name).exists() else tile_vsizip(name)
                watch.check(f"before {name}")
                meta = process_tile(name, src, WORK / name, pool, on_chunk=e_check)
                print(f"{name}: {meta['n_props']:,} proposals, {meta['n_crops']:,} crops, "
                      f"{meta['ground_km2']:,.0f} km2, {meta['seconds']:.0f}s (from E:); drive {watch.check()}",
                      flush=True)
            for item in iter(q.get, None):
                name, staged = item
                if isinstance(staged, Exception):
                    print(f"{name}: download failed: {staged}", flush=True)
                    continue
                src = f"/vsizip/{staged.as_posix()}/MurrayLab_GlobalCTXMosaic_V01_{name}/MurrayLab_CTX_V01_{name}_Mosaic.tif"
                meta = process_tile(name, src, WORK / name, pool)
                copy_to_e(staged, tile_zip(name), watch)
                slots.release()
                print(f"{name}: {meta['n_props']:,} proposals, {meta['n_crops']:,} crops, "
                      f"{meta['ground_km2']:,.0f} km2, {meta['seconds']:.0f}s; zip moved to E:; drive {watch.last}",
                      flush=True)
    except DriveTrouble as e:
        stop.set()
        print(f"STOPPED: {e}", flush=True)
        sys.exit(2)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
