"""Fetch HiRISE windows around candidates, reading only the JPEG 2000 packets needed (src/marscaves/hiread.py).

This is the driver used for the Dec 7 2026 check (about 3 MB a candidate). For each rank it:
- picks the newest HiRISE RDR covering the candidate (hirise_obs in outputs/<region>_candidates_top500.csv);
- reads a 1 km view at about 1 m/px around the CTX position;
- matches the 64 x 64 px CTX crop the model scored inside that view, resampled to 5 m/px, by normalised
  cross-correlation (CTX and HiRISE disagree by 30-205 m here), skipping windows more than 5% no-data;
- reads a full-resolution window around the matched position (2.4 x the CTX diameter, at least 160 m);
- writes b<rank>_1km.png, b<rank>_full.png/.npy, b<rank>_pair.png and batch_info.json (offset, best and
  runner-up NCC, MB fetched) to --out.
Weak matches (runner-up NCC close to the best) were redone by hand over 2 km views (ranks 241, 242, 340, 465);
the final crop centres are in outputs/<region>_hirise_check.csv (feature_x, feature_y). The first five candidates
(ranks 8-31) went through an earlier version of the same steps.
Stops after 70 MB in total and refuses any single read over 4 MB.
HiRISE: NASA/JPL-Caltech/UArizona (public domain).
Usage: python -I scripts/11a_hirise_fetch.py --region arsia --ranks 77,119,167 [--out outputs/hirise/raw]
"""
import argparse
import json
import math
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.windows import Window
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves import hiread as H  # noqa: E402
from marscaves.common import OUT, WORK  # noqa: E402

warnings.filterwarnings("ignore")
CAP_TOTAL, CAP_ONE = 70e6, 8e6


def pix(kv, lon, lat):
    """0-based (col, row) in an equirectangular RDR, from its PDS label keywords.

    Each image is projected on a sphere with the local radius of Mars at the projection's centre latitude, which the
    label gives in km as A_AXIS_RADIUS (PDS catalog file DSMAP.CAT). Until Dec 27 2026 this used the equatorial radius,
    3,396.19 km, for every image and looked up to 660 m too far east here.
    """
    r = kv["A_AXIS_RADIUS"] * 1000
    x = r * math.radians(lon % 360 - kv["CENTER_LONGITUDE"]) * math.cos(math.radians(kv["CENTER_LATITUDE"]))
    return (x / kv["MAP_SCALE"] + kv["SAMPLE_PROJECTION_OFFSET"],
            kv["LINE_PROJECTION_OFFSET"] - r * math.radians(lat) / kv["MAP_SCALE"])


def stretch(a):
    v = a[a > 0]
    if not v.size:
        return np.zeros(a.shape, np.uint8)
    lo, hi = np.percentile(v, [0.5, 99.5])
    return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def ctx_crop(tile, row, col):
    """The 64 x 64 px (320 m) crop stage 2 scored for this proposal."""
    d = WORK / tile
    meta = json.loads((d / "meta.json").read_text())
    crops = np.memmap(d / "crops.u8", dtype=np.uint8, mode="r", shape=(meta["n_crops"], 64, 64))
    p = pd.read_csv(d / "props.csv", usecols=["row", "col", "crop_idx"])
    p = p[p.crop_idx >= 0]
    dist, i = cKDTree(p[["row", "col"]].values).query([row, col])
    assert dist < 0.5
    return np.array(crops[int(p.crop_idx.values[i])], dtype=float)


def ncc(img, tpl):
    th, tw = tpl.shape
    t = (tpl - tpl.mean()) / (tpl.std() + 1e-9)
    out = np.full((img.shape[0] - th + 1, img.shape[1] - tw + 1), -1.0)
    for y in range(out.shape[0]):
        for x in range(out.shape[1]):
            w = img[y:y + th, x:x + tw]
            if (w <= 1).mean() > 0.05:
                continue  # no-data
            out[y, x] = ((w - w.mean()) / (w.std() + 1e-9) * t).mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--ranks", required=True, help="comma-separated candidate ranks")
    ap.add_argument("--out", default=str(OUT / "hirise" / "raw"))
    args = ap.parse_args()
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    ll = pd.read_csv(OUT / f"{args.region}_candidates_top500.csv", keep_default_na=False)
    info = dst / "batch_info.json"
    out = json.loads(info.read_text()) if info.exists() else {}
    tmp = dst / "tmp.j2k"
    cache = {}
    for rank in (int(x) for x in args.ranks.split(",")):
        if str(rank) in out:
            continue
        r = ll[ll["rank"] == rank].iloc[0]
        if not r.hirise_obs:
            print(f"#{rank}: no HiRISE image covers it")
            continue
        o = sorted(r.hirise_obs.split(";"))[-1]
        start = H.FETCHED[0]
        try:
            if o not in cache:
                kv, _ = H.label(o)
                cache[o] = (kv, H.J2K(o))
            kv, j = cache[o]
            s = kv["MAP_SCALE"]
            red = 2 if s < 0.3 else 1  # read the 1 km view at about 1 m/px
            s1 = s * (1 << red)
            col, row = pix(kv, r.lon, r.lat)
            half = int(500 / s)
            x0, y0 = max(0, int(col) - half), max(0, int(row) - half)
            x1, y1 = min(j.X, int(col) + half), min(j.Y, int(row) + half)
            idx, nb = j.plan(x0, y0, x1, y1, rmax=j.NL - red)
            assert nb < CAP_ONE / 2, nb
            cs, _ = j.fetch(idx)
            tmp.write_bytes(cs)
            with rasterio.open(tmp) as ds:
                w, h = x1 - x0, y1 - y0
                a = ds.read(1, window=Window(x0, y0, w, h), out_shape=(h >> red, w >> red)).astype(float)
            a8 = stretch(a)
            Image.fromarray(a8).save(dst / f"b{rank}_1km.png")
            # match the CTX crop (5 m/px) inside the 1 km view resampled to 5 m/px
            f = int(round(5 / s1))
            hh, ww = (a8.shape[0] // f) * f, (a8.shape[1] // f) * f
            h5 = a8[:hh, :ww].astype(float).reshape(hh // f, f, ww // f, f).mean(axis=(1, 3))
            c = ctx_crop(r.tile, r.row, r.col)
            m = ncc(h5, c)
            yy, xx = np.unravel_index(np.argmax(m), m.shape)
            mm = m.copy()
            mm[max(0, yy - 6):yy + 7, max(0, xx - 6):xx + 7] = -1  # runner-up, away from the best
            cxp = x0 + (xx + 32) * f * (1 << red)  # centre of the CTX crop, full-resolution pixels
            cyp = y0 + (yy + 32) * f * (1 << red)
            dx_m, dy_m = (cxp - col) * s, (cyp - row) * s
            size_m = max(160.0, 2.4 * float(r.diam_m))
            hf = int(size_m / 2 / s)
            fx0, fy0, fx1, fy1 = max(0, cxp - hf), max(0, cyp - hf), min(j.X, cxp + hf), min(j.Y, cyp + hf)
            idx, nb2 = j.plan(fx0, fy0, fx1, fy1)
            assert nb2 < CAP_ONE / 2, nb2
            cs, _ = j.fetch(idx)
            tmp.write_bytes(cs)
            with rasterio.open(tmp) as ds:
                fa = ds.read(1, window=Window(fx0, fy0, fx1 - fx0, fy1 - fy0)).astype(np.float32)
            np.save(dst / f"b{rank}_full.npy", fa)
            Image.fromarray(stretch(fa)).save(dst / f"b{rank}_full.png")
            # CTX | HiRISE pair, both 320 m across
            cyy, cxx = (cyp - y0) // (1 << red), (cxp - x0) // (1 << red)
            q = int(160 / s1)
            hs = a8[max(0, cyy - q):cyy + q, max(0, cxx - q):cxx + q].astype(float)
            cs5 = np.kron(c, np.ones((5, 5)))
            cs5 = (cs5 - cs5.min()) / (np.ptp(cs5) + 1e-9) * 255
            if hs.shape == (2 * q, 2 * q):
                hs = np.array(Image.fromarray(hs.astype(np.uint8)).resize((320, 320)), dtype=float)
                pair = np.hstack([cs5, np.full((320, 8), 255.0), hs]).astype(np.uint8)
                Image.fromarray(pair).save(dst / f"b{rank}_pair.png")
            out[str(rank)] = dict(obs=o, scale=s, inc=kv.get("INCIDENCE_ANGLE"), dx_m=round(dx_m), dy_m=round(dy_m),
                                  ncc=round(float(m.max()), 2), ncc2=round(float(mm.max()), 2),
                                  full=[int(fx0), int(fy0)], size_m=size_m,
                                  mb=round((H.FETCHED[0] - start) / 1e6, 2), d_cat_km=round(float(r.d_cat_km), 1),
                                  diam_ctx=round(float(r.diam_m)), lon_e360=round(float(r.lon_e360), 5),
                                  lat=round(float(r.lat), 5))
            print(f"#{rank} {o}: offset E{dx_m:+.0f} S{dy_m:+.0f} m, NCC {m.max():.2f}/{mm.max():.2f}, "
                  f"{out[str(rank)]['mb']} MB; total {H.FETCHED[0] / 1e6:.1f} MB", flush=True)
        except Exception as e:  # keep going; the failure is printed
            print(f"#{rank} {o}: FAILED {type(e).__name__}: {e}", flush=True)
            traceback.print_exc(limit=2)
        info.write_text(json.dumps(out, indent=1))
        if H.FETCHED[0] > CAP_TOTAL:
            print("total cap reached, stopping")
            break


if __name__ == "__main__":
    main()
