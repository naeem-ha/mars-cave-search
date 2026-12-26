"""Small cases with a known answer for the four steps that were wrong until December 27, 2026 (see the README).

Each right answer is worked out here from textbook formulas, without using the project's own functions.
Run: python tests/known_answers.py    or: python -m pytest tests/known_answers.py    (no data needed)
"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from marscaves.common import ground_share, xyz_metres  # noqa: E402

R = 3396190.0  # m, the sphere of the CTX mosaic and the equatorial radius of Mars
POLAR = 3376200.0  # m


def script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_area():
    """A band of 4 x 4 degrees, cut into 40,000 thin strips: width on the ground times height."""
    for south in (-16, -12, -8, -4):
        lat = np.radians(south + (np.arange(40_000) + 0.5) * 4 / 40_000)
        ground = (R * np.cos(lat) * math.radians(4) * R * math.radians(4) / 40_000).sum()
        on_map = (R * math.radians(4)) ** 2
        assert abs(ground_share(south, south + 4) * on_map / ground - 1) < 1e-6


def test_distance():
    """Walk 1,000 m from many places in every direction: the measured distance must be 1,000 m."""
    for lat in (-15.9, -8.0, -0.1):
        for lon in (-127.9, -120.0, -112.1):
            for turn in range(0, 360, 15):
                a, d, b = math.radians(turn), 1000 / R, math.radians(lat)
                lat2 = math.asin(math.sin(b) * math.cos(d) + math.cos(b) * math.sin(d) * math.cos(a))
                lon2 = math.radians(lon) + math.atan2(math.sin(a) * math.sin(d) * math.cos(b),
                                                      math.cos(d) - math.sin(b) * math.sin(lat2))
                p, q = xyz_metres([lon, math.degrees(lon2)], [lat, math.degrees(lat2)])
                assert abs(math.dist(p, q) - 1000) < 0.02


def test_random_points():
    """Every tile gets its share of the points by ground area, no matter the seed, and none lies near a catalog entry."""
    ev = script("04_evaluate.py")
    tiles = [{"lon0": lo, "lat0": la} for la in (-16, -12, -8, -4) for lo in (-128, -124, -120, -116)]
    area = np.array([math.sin(math.radians(t["lat0"] + 4)) - math.sin(math.radians(t["lat0"])) for t in tiles])
    avoid = xyz_metres([-126.0, -118.0], [-14.0, -2.0])
    for seed in range(5):
        pts = ev.random_points(tiles, avoid, 20_000, np.random.default_rng(seed))
        assert len(pts) == 20_000
        n = np.array([ev.in_tiles(pts[:, 0], pts[:, 1], [t]).sum() for t in tiles])
        want = 20_000 * area / area.sum()
        assert (np.abs(n - want) < 5 * np.sqrt(want)).all()
        near = np.linalg.norm(xyz_metres(pts[:, 0], pts[:, 1])[:, None] - avoid[None], axis=2).min()
        assert near > 2000


def test_hirise_position():
    """From a pixel to its place with the equations of the PDS file DSMAP.CAT, and back with pix()."""
    fetch = script("11a_hirise_fetch.py")
    for centre in (0, 5, 10, 15):
        c = math.radians(centre)
        local = R * POLAR / math.sqrt((POLAR * math.cos(c)) ** 2 + (R * math.sin(c)) ** 2)
        kv = {"A_AXIS_RADIUS": local / 1000, "CENTER_LATITUDE": -float(centre), "CENTER_LONGITUDE": 180.0,
              "MAP_SCALE": 0.25, "SAMPLE_PROJECTION_OFFSET": -14_200_000.0, "LINE_PROJECTION_OFFSET": -1_900_000.0}
        for col, row in ((0.0, 0.0), (12_345.0, 40_000.0)):
            lon = 180 + math.degrees((col - kv["SAMPLE_PROJECTION_OFFSET"]) * 0.25 / (local * math.cos(c)))
            lat = math.degrees((kv["LINE_PROJECTION_OFFSET"] - row) * 0.25 / local)
            got = fetch.pix(kv, lon, lat)
            assert abs(got[0] - col) < 0.01 and abs(got[1] - row) < 0.01


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name[5:].replace("_", " "))
