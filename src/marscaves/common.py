"""Shared paths, tile naming, catalog loading and Mars geometry."""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
# Raw CTX tiles (~2 GB each) and work files (detections, crops, the catalog) stay out of git, under data/ by
# default. Point elsewhere with MARS_CAVE_DATA_DIR / MARS_CAVE_WORK_DIR, or with a git-ignored
# config/paths.local.json such as {"data_dir": "E:/mars-data", "work_dir": "D:/mars-work"}.
_LOCAL = REPO / "config" / "paths.local.json"
_PATHS = json.loads(_LOCAL.read_text()) if _LOCAL.exists() else {}
DATA = Path(os.environ.get("MARS_CAVE_DATA_DIR") or _PATHS.get("data_dir") or REPO / "data")
WORKROOT = Path(os.environ.get("MARS_CAVE_WORK_DIR") or _PATHS.get("work_dir") or REPO / "data")
WORK = WORKROOT / "work"
OUT = REPO / "outputs"
MARS_R = 3396190.0  # metres, the sphere the CTX mosaic is projected on
TILE_URL = "https://murray-lab.caltech.edu/CTX/V01/tiles/MurrayLab_GlobalCTXMosaic_V01_{name}.zip"
CATALOG_URL = ("https://astrogeology.usgs.gov/ckan/dataset/c2960f77-ee20-4cc6-ac85-abbecc0fc7f6/resource/"
               "ccd54fb2-9a50-46bf-8971-80c241bb2f40/download/mars_cave_catalog.zip")
CATALOG_CSV = WORKROOT / "catalog" / "extracted" / "miscellaneous" / "Mars_Cave_Catalog_shapefile.csv"


def tile_zip(name: str) -> Path:
    return DATA / "ctx_zips" / f"MurrayLab_GlobalCTXMosaic_V01_{name}.zip"


def tile_tif(name: str) -> Path:
    return DATA / "ctx_tif" / f"MurrayLab_CTX_V01_{name}_Mosaic.tif"


def tile_vsizip(name: str) -> str:
    z = tile_zip(name).as_posix()
    return f"/vsizip/{z}/MurrayLab_GlobalCTXMosaic_V01_{name}/MurrayLab_CTX_V01_{name}_Mosaic.tif"


def tile_name(lon0: int, lat0: int) -> str:
    """Murray Lab tile name for the 4x4 degree tile whose south-west corner is (lon0, lat0)."""
    return f"E{lon0:04d}_N{lat0:03d}" if lon0 < 0 else f"E{lon0:03d}_N{lat0:03d}"


def load_region(name: str) -> dict:
    cfg = json.loads((REPO / "config" / "regions.json").read_text())
    reg = cfg[name]
    reg["tiles"] = [
        {"name": tile_name(lo, la), "lon0": lo, "lat0": la}
        for la in range(reg["lat_min"], reg["lat_max"], 4)
        for lo in range(reg["lon_min"], reg["lon_max"], 4)
    ]
    return reg


def load_catalog() -> pd.DataFrame:
    """Mars Global Cave Candidate Catalog (Cushing & Okubo 2016), longitudes in -180..180."""
    df = pd.read_csv(CATALOG_CSV)
    df.columns = [c.split(":")[0] for c in df.columns]
    df = df.rename(columns={"Label": "id", "TypeCode": "type", "Priority": "priority",
                            "APC_Diameter": "diameter_m", "APC_Depth": "depth_m",
                            "Comment": "comment", "longitude": "lon", "latitude": "lat"})
    df["lon"] = np.where(df["lon"] > 180, df["lon"] - 360, df["lon"])
    df["type"] = df["type"].replace({"smrp": "srp"})
    for c in ("diameter_m", "depth_m"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["id", "lon", "lat", "type", "priority", "diameter_m", "depth_m", "comment"]]


def local_xy(lon, lat, lon_ref, lat_ref):
    """Metres east/north of a reference point (fine for distances of a few km)."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    x = np.radians(lon - lon_ref) * MARS_R * math.cos(math.radians(lat_ref))
    y = np.radians(lat - lat_ref) * MARS_R
    return x, y


def xyz_metres(lon, lat):
    """Positions on the sphere in metres, one row (x, y, z) per point, for neighbour searches.

    The straight line between two rows is the distance on the ground to within 1 cm up to 10 km. (Until Dec 27 2026
    this was longitude x cos(latitude) and latitude, which measured 1,000 m as 739 to 1,354 m here: moving north
    also moved a point sideways.)
    """
    lo, la = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return MARS_R * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def ground_share(lat_south, lat_north):
    """Ground area as a share of map area for a band of the mosaic. The map draws every row as long as the equator."""
    a, b = math.radians(lat_south), math.radians(lat_north)
    return (math.sin(b) - math.sin(a)) / (b - a)
