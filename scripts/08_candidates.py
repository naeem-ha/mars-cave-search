"""New-candidate list and galleries.

- Uncatalogued: crop-pool proposals more than NEW_R from every catalog entry, ranked by their out-of-fold
  triage score (the model that scored a proposal never saw its tile).
- Pits in a chain are grouped: a proposal within NMS_R of a higher-ranked one is folded into it (chain_n
  counts the members).
- Each candidate is checked against HiRISE footprints (has it ever been imaged at ~0.25-0.5 m/px?).
- Context views (800 m) are cut in one sequential read per tile from the E: SSD, watched like stage 1.

Writes outputs/<region>_new_candidates.csv and outputs/figures/<region>_{candidates,catalog}_gallery.png.
Mars coordinates are not sensitive, so candidates can be published (unlike the wreck project).
Usage: python -I scripts/08_candidates.py --region arsia [--top 60]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves import detect  # noqa: E402
from marscaves.common import (MARS_R, OUT, WORK, load_catalog, load_region, tile_tif, tile_vsizip,  # noqa: E402
                              xy_metres)
from marscaves.diskwatch import DiskWatch  # noqa: E402
from marscaves.hirise import Coverage, fetch_footprints  # noqa: E402

NEW_R = 1000.0
NMS_R = 300.0
CTX = 160  # px context window (800 m)


def load_scored(region):
    reg = load_region(region)
    frames, tiles = [], []
    for t in reg["tiles"]:
        d = WORK / t["name"]
        if not (d / "triage.csv").exists():
            continue
        df = pd.read_csv(d / "props.csv")
        df = df.merge(pd.read_csv(d / "triage.csv"), on="crop_idx", how="inner")
        if (d / "artifacts.csv").exists():  # mosaic gaps (05b_artifacts.py)
            a = pd.read_csv(d / "artifacts.csv", usecols=["crop_idx", "artifact"])
            df = df[~df.crop_idx.isin(a.crop_idx[a.artifact])]
        df["tile"] = t["name"]
        frames.append(df)
        tiles.append(t)
    return pd.concat(frames, ignore_index=True), tiles


def context_views(points, watch):
    """points: DataFrame with tile, row, col, key. Returns {key: CTX x CTX uint8 array}."""
    out = {}
    h = CTX // 2
    for name, g in points.groupby("tile"):
        src = str(tile_tif(name)) if tile_tif(name).exists() else tile_vsizip(name)
        g = g.sort_values("row")
        with rasterio.open(src) as ds:
            for r0, buf_r0, buf in detect.iter_bands(ds, on_chunk=lambda row: watch.check(f"reading {name}")):
                if r0 > g.row.max():
                    break  # nothing further down this tile is needed
                sel = g[(g.row >= r0) & (g.row < r0 + detect.BLOCK)]
                for _, p in sel.iterrows():
                    rl, cl = int(round(p.row)) - buf_r0, int(round(p.col))
                    win = np.zeros((CTX, CTX), np.uint8)
                    y0, y1 = max(rl - h, 0), min(rl + h, buf.shape[0])
                    x0, x1 = max(cl - h, 0), min(cl + h, buf.shape[1])
                    win[y0 - (rl - h): y1 - (rl - h), x0 - (cl - h): x1 - (cl - h)] = buf[y0:y1, x0:x1]
                    out[p.key] = win
    return out


def tile_pixel(lon, lat, tiles):
    for t in tiles:
        if t["lon0"] <= lon < t["lon0"] + 4 and t["lat0"] <= lat < t["lat0"] + 4:
            meta = json.loads((WORK / t["name"] / "meta.json").read_text())
            a, b, c, d, e, f = meta["transform"]
            x, y = math.radians(lon) * MARS_R, math.radians(lat) * MARS_R
            return t["name"], (y - f) / e, (x - c) / a
    return None, None, None


def gallery(views, titles, path, ncol=6, marker=None, suptitle=""):
    n = len(views)
    nrow = math.ceil(n / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 2.1, nrow * 2.35))
    for ax in np.atleast_1d(axs).ravel():
        ax.axis("off")
    for ax, v, t in zip(np.atleast_1d(axs).ravel(), views, titles):
        ax.imshow(v, cmap="gray", vmin=0, vmax=255)
        if marker is not None:
            ax.plot([CTX / 2], [CTX / 2], marker, ms=9, mew=1.2, fillstyle="none")
        ax.set_title(t, fontsize=6.5)
    fig.suptitle(suptitle, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--gallery", type=int, default=30)
    args = ap.parse_args()
    df, tiles = load_scored(args.region)
    cat = load_catalog()
    inside = np.zeros(len(cat), bool)
    for t in tiles:
        inside |= ((cat.lon >= t["lon0"]) & (cat.lon < t["lon0"] + 4) & (cat.lat >= t["lat0"]) &
                   (cat.lat < t["lat0"] + 4)).values
    cat = cat[inside].reset_index(drop=True)
    df["x"], df["y"] = xy_metres(df.lon.values, df.lat.values)
    cx, cy = xy_metres(cat.lon.values, cat.lat.values)
    d_cat, _ = cKDTree(np.c_[cx, cy]).query(np.c_[df.x, df.y])
    new = df[(d_cat > NEW_R) & df.triage.notna()].sort_values("triage", ascending=False).reset_index(drop=True)
    # greedy grouping of chains
    tree = cKDTree(np.c_[new.x, new.y])
    taken = np.zeros(len(new), bool)
    keep, chain = [], []
    for i in range(len(new)):
        if taken[i]:
            continue
        nb = tree.query_ball_point([new.x[i], new.y[i]], NMS_R)
        taken[nb] = True
        keep.append(i)
        chain.append(len(nb))
        if len(keep) >= args.top:
            break
    cand = new.loc[keep].copy()
    cand["chain_n"] = chain
    cov = Coverage(fetch_footprints(args.region))
    cand["hirise_obs"] = [";".join(cov.covering(lo, la)) for lo, la in zip(cand.lon, cand.lat)]
    cand["rank"] = np.arange(1, len(cand) + 1)
    cand["diam_m"] = 2 * np.sqrt(cand.area_px / math.pi) * 5.0
    cand["lon_e360"] = cand.lon % 360
    cols = ["rank", "triage", "lon", "lat", "lon_e360", "diam_m", "area_px", "rel_min", "chain_n", "hirise_obs",
            "tile", "row", "col"]
    OUT.mkdir(parents=True, exist_ok=True)
    cand[cols].to_csv(OUT / f"{args.region}_new_candidates.csv", index=False, float_format="%.5f")
    n_cov = int((cand.hirise_obs != "").sum())
    print(f"{len(cand)} candidates; {n_cov} inside a HiRISE footprint, {len(cand) - n_cov} never imaged by HiRISE")

    # catalog examples: found and missed at the triage score's recall-0.5 operating point
    m = json.loads((OUT / f"{args.region}_triage_metrics.json").read_text())
    thr = m["operating_points"]["0.5"]["threshold"]
    tree_all = cKDTree(np.c_[df.x, df.y])
    s = df.triage.values
    found = []
    for x, y in zip(cx, cy):
        idx = tree_all.query_ball_point([x, y], m["radius_m"])
        found.append(bool(idx) and np.nanmax(s[idx]) >= thr)
    cat["found"] = found
    rng = np.random.default_rng(0)
    ex = pd.concat([cat[cat.found].sample(min(18, int(cat.found.sum())), random_state=1),
                    cat[~cat.found].sample(min(12, int((~cat.found).sum())), random_state=1)])
    pts = []
    for _, r in cand.head(args.gallery).iterrows():
        pts.append({"tile": r.tile, "row": r.row, "col": r.col, "key": f"c{r['rank']}"})
    for _, r in ex.iterrows():
        name, row, col = tile_pixel(r.lon, r.lat, tiles)
        if name:
            pts.append({"tile": name, "row": row, "col": col, "key": r.id})
    watch = DiskWatch(max_retries=5)
    views = context_views(pd.DataFrame(pts), watch)
    figs = OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cv, ct = [], []
    for _, r in cand.head(args.gallery).iterrows():
        cv.append(views[f"c{r['rank']}"])
        hi = "HiRISE: yes" if r.hirise_obs else "HiRISE: never"
        ct.append(f"#{r['rank']}  score {r.triage:.1f}  ~{r.diam_m:.0f} m\n{r.lat:.3f}N {r.lon_e360:.3f}E  {hi}")
    gallery(cv, ct, figs / f"{args.region}_candidates_gallery.png",
            suptitle="Top uncatalogued pit candidates (CTX mosaic, 800 m views; score from a model that never saw the tile)")
    ev, et = [], []
    for _, r in ex.iterrows():
        if r.id in views:
            ev.append(views[r.id])
            et.append(f"{r.id} ({r.type}, p{r.priority})\n{'FOUND' if r.found else 'missed'}")
    gallery(ev, et, figs / f"{args.region}_catalog_gallery.png", marker="r+",
            suptitle="Catalog entries (red + = catalog position; 800 m views), found vs missed at 50% recall")
    print("drive log during context reads:", watch.last)


if __name__ == "__main__":
    main()
