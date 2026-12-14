"""Overview map: HiRISE footprints, catalog entries and the top uncatalogued candidates for a region.

Reads the HiRISE cache (06_hirise.py), the catalog and outputs/<region>_new_candidates.csv (08_candidates.py).
Saves outputs/figures/<region>_map.png.
Usage: python -I scripts/09_map.py --region arsia
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from shapely import wkt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves.common import OUT, load_catalog, load_region  # noqa: E402
from marscaves.hirise import fetch_footprints  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    args = ap.parse_args()
    reg = load_region(args.region)
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    for p in fetch_footprints(args.region):
        g = p.get("Footprint_C0_geometry")
        if not g:
            continue
        geom = wkt.loads(g)
        for poly in getattr(geom, "geoms", [geom]):
            x, y = poly.exterior.xy
            ax.fill(x, y, color="#9e9e9e", alpha=0.35, lw=0)
    cat = load_catalog()
    cat = cat[(cat.lon >= reg["lon_min"]) & (cat.lon < reg["lon_max"]) & (cat.lat >= reg["lat_min"]) &
              (cat.lat < reg["lat_max"])]
    ax.scatter(cat.lon, cat.lat, s=7, color="#1f77b4", label=f"catalog entries (MGC3, n={len(cat)})", zorder=3)
    cand = pd.read_csv(OUT / f"{args.region}_new_candidates.csv")
    cov = cand.hirise_obs.fillna("").astype(str) != ""
    ax.scatter(cand.lon[~cov], cand.lat[~cov], s=34, marker="*", color="#d62728", zorder=4,
               label=f"new candidates never imaged by HiRISE (n={int((~cov).sum())})")
    ax.scatter(cand.lon[cov], cand.lat[cov], s=34, marker="*", facecolor="none", edgecolor="#d62728", zorder=4,
               label=f"new candidates inside a HiRISE footprint (n={int(cov.sum())})")
    for _, r in cand.head(10).iterrows():
        ax.annotate(str(int(r["rank"])), (r.lon, r.lat), xytext=(3, 3), textcoords="offset points", fontsize=6.5,
                    color="#d62728")
    ax.fill([], [], color="#9e9e9e", alpha=0.35, label="HiRISE footprints (0.25-0.5 m/px)")
    for lo in range(reg["lon_min"], reg["lon_max"] + 1, 4):
        ax.axvline(lo, color="k", lw=0.3, alpha=0.4)
    for la in range(reg["lat_min"], reg["lat_max"] + 1, 4):
        ax.axhline(la, color="k", lw=0.3, alpha=0.4)
    ax.set_xlim(reg["lon_min"], reg["lon_max"])
    ax.set_ylim(reg["lat_min"], reg["lat_max"])
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N, planetocentric)")
    ax.set_title("Arsia Mons: catalogued cave candidates, HiRISE coverage and top new candidates\n"
                 "(grid = 4° CTX mosaic tiles; numbers = candidate rank)", fontsize=9)
    ax.legend(fontsize=7, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    out = OUT / "figures" / f"{args.region}_map.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
