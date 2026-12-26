"""Score proposals against the Mars Global Cave Candidate Catalog, with a chance baseline.

For a score and a threshold t:
- recall: share of catalog entries (inside processed tiles) with at least one proposal scoring >= t within R m;
- other detections: proposals scoring >= t farther than R from every catalog entry, per 100 km^2;
- chance: the same "recall" for random points over the whole region, at least 2 km from any catalog entry. Catalog coordinates can be
  several hundred metres off (Cushing & Okubo 2016), so R is wide, and in busy terrain a wide circle catches
  something by luck; the chance curve shows how much.

Writes outputs/<region>_<score>_metrics.json (aggregate numbers only).
Usage: python -I scripts/04_evaluate.py --region arsia [--radius 500] [--scores drop sbasic disk ztex triage]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves.common import OUT, WORK, ground_share, load_catalog, load_region, xyz_metres  # noqa: E402
from marscaves.detect import TEX_FLOOR  # noqa: E402

# the 16 Arsia tiles hold ~9 million proposals; read only what the scores need
PROP_COLS = ("lon", "lat", "bg", "a_min", "area_px", "fill", "tex", "crop_idx")


def load_props(region):
    reg = load_region(region)
    frames, tiles = [], []
    for t in reg["tiles"]:
        d = WORK / t["name"]
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        df = pd.read_csv(d / "props.csv", usecols=lambda c: c in PROP_COLS,
                         dtype={c: np.float32 for c in PROP_COLS if c not in ("lon", "lat", "crop_idx")})
        df["tile"] = t["name"]
        tri = d / "triage.csv"
        if tri.exists():
            df = df.merge(pd.read_csv(tri)[["crop_idx", "triage"]], on="crop_idx", how="left")
            art = d / "artifacts.csv"  # mosaic gaps flagged by 05b_artifacts.py lose their triage score
            if art.exists():
                a = pd.read_csv(art, usecols=["crop_idx", "artifact"])
                df.loc[df.crop_idx.isin(a.crop_idx[a.artifact]), "triage"] = np.nan
        frames.append(df)
        # tiles processed before Dec 27 2026 hold the area on the map only ("valid_km2")
        tiles.append(dict(t, ground_km2=meta.get("ground_km2") or meta["valid_km2"] * ground_share(t["lat0"], t["lat0"] + 4)))
    if not frames:
        raise SystemExit("no processed tiles")
    df = pd.concat(frames, ignore_index=True)
    df["tile"] = df["tile"].astype("category")
    df["drop"] = df.bg - df.a_min
    df["sbasic"] = df["drop"] * np.sqrt(df.area_px)
    df["disk"] = df["sbasic"] * df["fill"].clip(upper=1)
    if "tex" in df:
        df["ztex"] = df["sbasic"] / df["tex"].clip(lower=TEX_FLOOR)
    return df, tiles


def in_tiles(lon, lat, tiles):
    m = np.zeros(len(lon), bool)
    for t in tiles:
        m |= (lon >= t["lon0"]) & (lon < t["lon0"] + 4) & (lat >= t["lat0"]) & (lat < t["lat0"] + 4)
    return m


def random_points(tiles, avoid_xyz, n, rng, min_dist=2000):
    """n random places at least min_dist from avoid_xyz, spread over all the tiles: every km^2 of ground is equally likely.

    (Until Dec 27 2026 each round drew all its points in one tile, so 4,000 points came from 2 of the 16 tiles.)
    """
    tree = cKDTree(avoid_xyz)
    lon0, lat0 = (np.array([t[k] for t in tiles], float) for k in ("lon0", "lat0"))
    share = np.array([ground_share(a, a + 4) for a in lat0])
    out = []
    while sum(map(len, out)) < n:
        i = rng.choice(len(tiles), n, p=share / share.sum())
        lon = lon0[i] + 0.02 + rng.random(n) * 3.96
        south, north = np.sin(np.radians(lat0[i] + 0.02)), np.sin(np.radians(lat0[i] + 3.98))
        lat = np.degrees(np.arcsin(south + rng.random(n) * (north - south)))
        d, _ = tree.query(xyz_metres(lon, lat))
        out.append(np.c_[lon, lat][d > min_dist])
    return np.concatenate(out)[:n]


def best_score_near(prop_tree, scores, pts_xyz, radius):
    """Highest proposal score within radius of each point (-inf if none)."""
    best = np.full(len(pts_xyz), -np.inf)
    for i, idx in enumerate(prop_tree.query_ball_point(pts_xyz, radius)):
        if idx:
            best[i] = scores[idx].max()
    return best


def curve(df, score, prop_xyz, cat_xyz, rand_xyz, area_km2, radius, n_thr=90):
    s = df[score].values.astype(float)
    ok = np.isfinite(s)
    tree = cKDTree(prop_xyz[ok])
    s_ok = s[ok]
    cat_best = best_score_near(tree, s_ok, cat_xyz, radius)
    rand_best = best_score_near(tree, s_ok, rand_xyz, radius)
    d_cat, _ = cKDTree(cat_xyz).query(prop_xyz[ok])
    far = d_cat > radius
    # thresholds keep the top 0.001% ... 100% of proposals, log-spaced, so the strict end is resolved
    top = np.logspace(-5, 0, n_thr)
    thr = np.unique(np.quantile(s_ok, 1 - top))
    rows = []
    for t in thr:
        rows.append({"threshold": float(t),
                     "recall": float((cat_best >= t).mean()),
                     "chance": float((rand_best >= t).mean()),
                     "other_per_100km2": float(((s_ok >= t) & far).sum() / area_km2 * 100),
                     "all_per_100km2": float((s_ok >= t).sum() / area_km2 * 100)})
    return rows, cat_best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--radius", type=float, default=500)
    ap.add_argument("--scores", nargs="*", default=["drop", "sbasic", "disk", "ztex", "triage"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random", type=int, default=100_000, help="number of random points for the chance curve")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    df, tiles = load_props(args.region)
    prop_xyz = xyz_metres(df.lon.values, df.lat.values)
    cat = load_catalog()
    cat = cat[in_tiles(cat.lon.values, cat.lat.values, tiles)].reset_index(drop=True)
    cat_xyz = xyz_metres(cat.lon.values, cat.lat.values)
    rnd = random_points(tiles, cat_xyz, args.random, rng)
    rand_xyz = xyz_metres(rnd[:, 0], rnd[:, 1])
    area = sum(t["ground_km2"] for t in tiles)
    print(f"{len(tiles)} tiles, {area:,.0f} km2, {len(df):,} proposals, {len(cat)} catalog entries")
    OUT.mkdir(parents=True, exist_ok=True)
    for score in args.scores:
        if score not in df or df[score].notna().sum() == 0:
            continue
        rows, cat_best = curve(df, score, prop_xyz, cat_xyz, rand_xyz, area, args.radius)
        # operating points: the strictest threshold reaching each recall level
        ops = {}
        for target in (0.3, 0.5, 0.7, 0.8):
            hit = [r for r in rows if r["recall"] >= target]
            if hit:
                ops[str(target)] = min(hit, key=lambda r: r["all_per_100km2"])
        # fixed budgets: the loosest threshold keeping at most B detections per 100 km^2
        budgets = {}
        for b in (0.1, 0.3, 1, 3, 10, 30):
            fit = [r for r in rows if r["all_per_100km2"] <= b]
            if fit:
                budgets[str(b)] = max(fit, key=lambda r: r["all_per_100km2"])
        by = {}
        if ops.get("0.5"):
            t = ops["0.5"]["threshold"]
            found = cat_best >= t
            for col in ("type", "priority"):
                g = pd.DataFrame({"k": cat[col].astype(str), "f": found}).groupby("k")["f"]
                by[col] = {k: {"n": int(v.size), "found": int(v.sum())} for k, v in g}
        res = {"region": args.region, "score": score, "radius_m": args.radius, "tiles": [t["name"] for t in tiles],
               "ground_km2": area, "n_random": len(rnd), "n_proposals": int(df[score].notna().sum()), "n_catalog": len(cat),
               "operating_curve": rows, "operating_points": ops, "budgets": budgets, "at_recall_0.5_by": by}
        (OUT / f"{args.region}_{score}_metrics.json").write_text(json.dumps(res, indent=1))
        line = ", ".join(f"R{k}: {v['all_per_100km2']:.1f}/100km2 (chance {v['chance']:.2f})" for k, v in ops.items())
        print(f"{score:7s} {line}")
        line = ", ".join(f"<={k}: recall {v['recall']:.3f} vs chance {v['chance']:.4f}" for k, v in budgets.items())
        print(f"{'':7s} budgets per 100 km2: {line}")


if __name__ == "__main__":
    main()
