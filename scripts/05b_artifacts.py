"""Flag mosaic artifacts in the crop pool: data gaps with straight, pixel-aligned edges.

The mosaic marks NoData with 0, and its stretch also clips the deepest pit shadows to 0 (or a flat 1-2 DN).
Stage 1 treats only zero regions >= 61 px across as NoData, so two kinds of gap slip through as "dark
components": thin stair-step gaps between CTX strips, and small flat blocks (e.g. 10 x 10 px of DN 1).
Both have straight edges that follow the pixel grid exactly, with a sharp jump to normal ground. Clipped
shadows are flat too, but their edges are ragged.

Rule, in two steps:
1. Screen: a straight edge at least EDGE_MIN px long, along a row or column, where a flat value in 0..FLAT_MAX
   meets pixels at least JUMP DN brighter.
2. Confirm: the flat region is rectilinear: its rows (or columns) keep the same start and end positions as
   the previous row at least RECT_FRAC of the time. A digitized circle also has short straight runs at its
   extremes, and a pit's half-disc shadow can have a straight terminator, but their widths change row by row.
The zero padding of crops that overhang the tile edge is ignored. Earlier versions, kept as a warning:
- Long zero runs plus flat 6 x 6 blocks removed real pit shadows (clipped flat) and tile-edge padding:
  58 catalog matches lost.
- The straight-edge screen alone removed big round pits and pit-chain shadows: 7 catalog matches lost.

Writes work/<tile>/artifacts.csv (crop_idx, edge, artifact). 04_evaluate.py and 08_candidates.py drop flagged
proposals from the triage score.
Usage: python -I scripts/05b_artifacts.py --region arsia
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scipy import ndimage as ndi  # noqa: E402

from marscaves.common import WORK, load_region  # noqa: E402

EDGE_MIN = 8    # px; first screen
FLAT_MAX = 2    # DN
JUMP = 20       # DN
RECT_PX = 30    # px; smallest flat region tested for rectilinearity
RECT_FRAC = 0.7
TILE_PX = 47420  # every 4 x 4 degree Murray Lab tile is 47,420 px square
CROP = 64


def longest_straight_edge(x, inside):
    """x: (N, 64, 64) uint8 crops; inside: (N, 64, 64) bool, False on padding beyond the tile edge.
    Returns, per crop, the longest straight edge where a flat dark value meets much brighter pixels."""
    x = x.astype(np.int16)
    best = np.zeros(len(x), np.int32)
    for v in range(FLAT_MAX + 1):
        flat = (x == v) & inside
        # edges between columns j and j+1 (vertical edges), counted down the rows; then rows (horizontal edges)
        for a, b, ins_a, ins_b in ((flat[:, :, :-1], x[:, :, 1:], inside[:, :, :-1], inside[:, :, 1:]),
                                   (flat[:, :, 1:], x[:, :, :-1], inside[:, :, 1:], inside[:, :, :-1]),
                                   (flat[:, :-1, :].transpose(0, 2, 1), x[:, 1:, :].transpose(0, 2, 1),
                                    inside[:, :-1, :].transpose(0, 2, 1), inside[:, 1:, :].transpose(0, 2, 1)),
                                   (flat[:, 1:, :].transpose(0, 2, 1), x[:, :-1, :].transpose(0, 2, 1),
                                    inside[:, 1:, :].transpose(0, 2, 1), inside[:, :-1, :].transpose(0, 2, 1))):
            e = a & (b >= v + JUMP) & ins_a & ins_b          # (N, rows, cols-1)
            run = np.zeros((e.shape[0], e.shape[2]), np.int32)
            for r in range(e.shape[1]):
                run = (run + 1) * e[:, r, :]
                best = np.maximum(best, run.max(1))
    return best


def rectilinear(crop, inside):
    """Does a flat dark region (one value in 0..FLAT_MAX, >= RECT_PX px) have rows (or columns) that start and
    end at the same position as the previous one at least RECT_FRAC of the time? Data blocks and gap bands do;
    round pits and half-disc shadows change width almost every row."""
    for v in range(FLAT_MAX + 1):
        lab, n = ndi.label((crop == v) & inside)
        for i in range(1, n + 1):
            m = lab == i
            if m.sum() < RECT_PX:
                continue
            for mm in (m, m.T):
                rows = np.nonzero(mm.any(1))[0]
                if len(rows) < 6:
                    continue
                seg = mm[rows]
                starts = seg.argmax(1)
                ends = seg.shape[1] - 1 - seg[:, ::-1].argmax(1)
                same = (np.diff(starts) == 0) & (np.diff(ends) == 0)
                if same.mean() >= RECT_FRAC:
                    return True
    return False


def inside_mask(rows, cols):
    """(N, 64, 64) bool: which crop pixels fall inside the tile (crops are centred on round(row), round(col))."""
    h = CROP // 2
    r0 = np.round(rows).astype(int) - h
    c0 = np.round(cols).astype(int) - h
    rr = r0[:, None] + np.arange(CROP)[None, :]
    cc = c0[:, None] + np.arange(CROP)[None, :]
    return ((rr >= 0) & (rr < TILE_PX))[:, :, None] & ((cc >= 0) & (cc < TILE_PX))[:, None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    args = ap.parse_args()
    tot = {"crops": 0, "artifacts": 0}
    for t in load_region(args.region)["tiles"]:
        d = WORK / t["name"]
        if not (d / "meta.json").exists():
            continue
        n = json.loads((d / "meta.json").read_text())["n_crops"]
        crops = np.memmap(d / "crops.u8", dtype=np.uint8, mode="r", shape=(n, CROP, CROP))
        p = pd.read_csv(d / "props.csv", usecols=["row", "col", "crop_idx"])
        p = p[p.crop_idx >= 0].sort_values("crop_idx")
        assert len(p) == n and (p.crop_idx.values == np.arange(n)).all()
        edge = np.zeros(n, np.int32)
        for i in range(0, n, 20000):
            sl = slice(i, min(i + 20000, n))
            edge[sl] = longest_straight_edge(np.asarray(crops[sl]), inside_mask(p.row.values[sl], p.col.values[sl]))
        art = np.zeros(n, bool)
        for k in np.nonzero(edge >= EDGE_MIN)[0]:
            ins = inside_mask(p.row.values[k:k + 1], p.col.values[k:k + 1])[0]
            art[k] = rectilinear(np.asarray(crops[k]), ins)
        pd.DataFrame({"crop_idx": np.arange(n), "edge": edge, "artifact": art}).to_csv(d / "artifacts.csv",
                                                                                     index=False)
        tot["crops"] += n
        tot["artifacts"] += int(art.sum())
        print(f"{t['name']}: {n:,} crops, {int(art.sum()):,} flagged as data-gap artifacts",
              flush=True)
    print(tot)


if __name__ == "__main__":
    main()
