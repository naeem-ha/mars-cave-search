"""Cache HiRISE footprints for the region (PDS ODE REST API) and report catalog coverage.

Usage: python -I scripts/06_hirise.py --region arsia
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves.common import load_catalog, load_region  # noqa: E402
from marscaves.hirise import Coverage, fetch_footprints  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    args = ap.parse_args()
    reg = load_region(args.region)
    prods = fetch_footprints(args.region)
    cov = Coverage(prods)
    print(f"{len(prods)} HiRISE RDR products ({len({p['Observation_id'] for p in prods})} observations)")
    cat = load_catalog()
    cat = cat[(cat.lon >= reg["lon_min"]) & (cat.lon < reg["lon_max"]) & (cat.lat >= reg["lat_min"]) &
              (cat.lat < reg["lat_max"])]
    covered = [bool(cov.covering(lo, la)) for lo, la in zip(cat.lon, cat.lat)]
    print(f"catalog entries in region: {len(cat)}; inside a HiRISE footprint: {sum(covered)}")


if __name__ == "__main__":
    main()
