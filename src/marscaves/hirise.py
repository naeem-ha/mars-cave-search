"""HiRISE footprints from the PDS Orbital Data Explorer (ODE) REST API, cached on disk, and point tests."""
import json
import time

import requests
from shapely import wkt
from shapely.geometry import Point
from shapely.strtree import STRtree

from .common import WORKROOT, load_region

ODE = "https://oderest.rsl.wustl.edu/live2/"
UA = {"User-Agent": "mars-cave-search/0.1 (research script)"}


def fetch_footprints(region):
    reg = load_region(region)
    cache = WORKROOT / "hirise" / f"{region}_hirise_rdr.json"
    if cache.exists():
        return json.loads(cache.read_text())
    params = {"query": "product", "results": "m", "target": "mars", "ihid": "MRO", "iid": "HIRISE",
              "pt": "RDRV11", "westernlon": reg["lon_min"] % 360, "easternlon": reg["lon_max"] % 360,
              "minlat": reg["lat_min"], "maxlat": reg["lat_max"], "output": "JSON", "limit": 100}
    out, offset = [], 0
    while True:
        r = requests.get(ODE, params=dict(params, offset=offset), headers=UA, timeout=180)
        r.raise_for_status()
        prods = r.json()["ODEResults"].get("Products", {}).get("Product", [])
        if isinstance(prods, dict):
            prods = [prods]
        for p in prods:
            out.append({k: p.get(k) for k in ("pdsid", "Observation_id", "Observation_time", "Comment",
                                               "Footprint_C0_geometry", "Map_scale", "Incidence_angle")})
        if len(prods) < params["limit"]:
            break
        offset += params["limit"]
        time.sleep(1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


class Coverage:
    def __init__(self, products):
        self.products = [p for p in products if p.get("Footprint_C0_geometry")]
        self.geoms = [wkt.loads(p["Footprint_C0_geometry"]) for p in self.products]
        self.tree = STRtree(self.geoms)

    def covering(self, lon, lat):
        """HiRISE observations whose footprint contains (lon, lat); lon in -180..180, planetocentric."""
        hits = self.tree.query(Point(lon, lat), predicate="intersects")
        return sorted({self.products[i]["Observation_id"] for i in hits})
