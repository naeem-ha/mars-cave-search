"""Stage 1: find dark, compact shadows (pit- and skylight-like) in a CTX mosaic tile.

A classical detector; nothing here is trained on the cave catalog.
- Local background: the mean brightness over a 101 px (~500 m) box, using valid pixels only.
- A pixel is "dark" if it is at most REL x the local mean and at least T_DARK DN below it.
- Dark pixels are grouped into connected components at two levels: REL_A (loose) and REL_B (strict).
  Strict components are kept only where the loose component around them was too large (a pit inside a
  dark slope or a dark floor), so each feature is reported once.
- Each component gets shape and darkness features, including a black top-hat (121 px grey closing minus the
  image) as a second darkness measure.

- Texture: tex is the mean |image - local mean| over ~1 km around each component. Wind-ridged or knobby
  terrain casts a shadow behind every ridge, so darkness alone floods such blocks with proposals (tile
  E-128_N-16: 700,000 crops in its first quarter). ztex = drop x sqrt(area) / max(tex, TEX_FLOOR) asks how
  dark and big a component is for its surroundings; it ranks components inside each block.
- Per-block caps (so no tile can flood the disk): at most MAX_PROPS_BLOCK proposals and MAX_CROPS_BLOCK crops
  per 4096 px block, the highest-ztex ones. The run records how many were cut.

0 is NoData in the mosaic, but its stretch also clips the deepest pit shadows to 0, so only zero regions at
least NODATA_MIN px across count as NoData.
"""
import math

import numpy as np
import pandas as pd
from rasterio.windows import Window
from scipy import ndimage as ndi

BLOCK = 4096
MARGIN = 192
BG_WIN = 101        # px; local mean window (~500 m)
CLOSE = 121         # px; grey closing for the top-hat feature (~600 m)
T_DARK = 25         # DN below the local mean
REL_A = 0.65        # loose level: <= 65% of the local mean
REL_B = 0.35        # strict level, used inside loose components that are too big
MIN_AREA = 3        # px (75 m^2)
MAX_AREA = 15000    # px (0.375 km^2, a ~690 m disk); bigger dark regions are terrain, not entrances
CORE_DROP = 40      # keep a component only if its darkest pixel is >= 40 DN below the local mean
NODATA_MIN = 61     # px
CROP = 64
# proposals that get an image crop (the pool for stage-2 triage): dark, or big and dark.
# Thresholds are the 90th percentiles on tile E-124_N-12 (drop = local mean - darkest pixel); every catalog
# entry visible in that tile has its best match above one of them.
CROP_MIN_DROP = 82
CROP_MIN_SBASIC = 450  # drop x sqrt(area)
TEX_DS = 4             # the texture map is computed at 1/4 resolution
TEX_WIN = 51           # downsampled px (~1 km)
TEX_FLOOR = 4.0        # DN; smooth plains have tex of a few DN
MAX_PROPS_BLOCK = 5000   # ~1,200 per 100 km2, far above any useful operating point
MAX_CROPS_BLOCK = 600    # tile E-124_N-12 averaged ~320 crops per block under the threshold rule
CONN8 = np.ones((3, 3), int)
PARAMS = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}


def _features(lab, ids_keep, a, bg, th, rr0, cc0):
    m = int(lab.max()) + 1
    rows, cols = np.nonzero(lab)
    ids = lab[rows, cols]
    area = np.bincount(ids, minlength=m).astype(np.float64)
    av = a[rows, cols].astype(np.float64)
    bv = bg[rows, cols].astype(np.float64)
    tv = th[rows, cols].astype(np.float64)
    r = rows.astype(np.float64); c = cols.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        rc = np.bincount(ids, r, m) / area; cc = np.bincount(ids, c, m) / area
        vrr = np.bincount(ids, r * r, m) / area - rc ** 2 + 1 / 12
        vcc = np.bincount(ids, c * c, m) / area - cc ** 2 + 1 / 12
        vrc = np.bincount(ids, r * c, m) / area - rc * cc
        tr = vrr + vcc; det = vrr * vcc - vrc ** 2
        disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
        l1 = tr / 2 + disc; l2 = np.maximum(tr / 2 - disc, 1e-6)
        a_mean = np.bincount(ids, av, m) / area
        b_mean = np.bincount(ids, bv, m) / area
        t_mean = np.bincount(ids, tv, m) / area
    a_min = np.asarray(ndi.minimum(a, lab, np.arange(m)), float)
    t_max = np.asarray(ndi.maximum(th, lab, np.arange(m)), float)
    inner = ndi.binary_erosion(lab > 0, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool))
    perim = np.bincount(lab[(lab > 0) & ~inner], minlength=m).astype(np.float64)
    k = ids_keep
    return pd.DataFrame({
        "row": rr0 + rc[k], "col": cc0 + cc[k], "area_px": area[k],
        "elong": np.sqrt(l1[k] / l2[k]), "fill": area[k] / (4 * math.pi * np.sqrt(l1[k] * l2[k])),
        "circ": 4 * math.pi * area[k] / np.maximum(perim[k], 1) ** 2,
        "a_mean": a_mean[k], "a_min": a_min[k], "bg": b_mean[k],
        "th_mean": t_mean[k], "th_max": t_max[k],
    })


def block_features(args):
    """Features for one block held in memory. a: uint8 array covering rows rr0.. and cols cc0.. of the tile;
    only components whose centroid falls in the core [r0, r0+BLOCK) x [c0, c0+BLOCK) are returned."""
    a, rr0, cc0, r0, c0 = args
    zero = (a == 0).astype(np.uint8)
    valid = ~(ndi.maximum_filter(ndi.minimum_filter(zero, size=NODATA_MIN), size=NODATA_MIN) > 0)
    n_valid_core = int(valid[r0 - rr0: r0 - rr0 + BLOCK, c0 - cc0: c0 - cc0 + BLOCK].sum())
    if n_valid_core == 0:
        return None, 0, 0
    af = a.astype(np.float32)
    vf = valid.astype(np.float32)
    bg = ndi.uniform_filter(af * vf, size=BG_WIN) / np.maximum(ndi.uniform_filter(vf, size=BG_WIN), 1e-3)
    th = ndi.grey_closing(a, size=(CLOSE, CLOSE)).astype(np.int16) - a.astype(np.int16)
    valid_e = ndi.binary_erosion(valid, structure=np.ones((3, 3), bool), iterations=8)
    drop = bg - af
    # texture: mean |image - local mean| of valid pixels over ~1 km, on a 1/4-resolution grid
    h4, w4 = a.shape[0] // TEX_DS, a.shape[1] // TEX_DS
    hh, ww = h4 * TEX_DS, w4 * TEX_DS
    dev4 = (np.abs(drop[:hh, :ww]) * vf[:hh, :ww]).reshape(h4, TEX_DS, w4, TEX_DS).sum((1, 3))
    v4 = vf[:hh, :ww].reshape(h4, TEX_DS, w4, TEX_DS).sum((1, 3))
    tex4 = ndi.uniform_filter(dev4, size=TEX_WIN) / np.maximum(ndi.uniform_filter(v4, size=TEX_WIN), 1e-3)
    del dev4, v4
    frames = []
    lab_a, n_a = ndi.label(valid_e & (af <= REL_A * bg) & (drop >= T_DARK), structure=CONN8)
    big_a = np.zeros(1, bool)
    if n_a:
        area_a = np.bincount(lab_a.ravel(), minlength=n_a + 1)
        ok = np.nonzero((area_a >= MIN_AREA) & (area_a <= MAX_AREA))[0]
        ok = ok[ok > 0]
        if ok.size:
            f = _features(lab_a, ok, a, bg, th, rr0, cc0)
            f["level"] = "A"
            frames.append(f)
        big_a = area_a > MAX_AREA
        big_a[0] = False
    if big_a.any():
        lab_b, n_b = ndi.label(valid_e & (af <= REL_B * bg) & (drop >= T_DARK) & big_a[lab_a], structure=CONN8)
        if n_b:
            area_b = np.bincount(lab_b.ravel(), minlength=n_b + 1)
            ok = np.nonzero((area_b >= MIN_AREA) & (area_b <= MAX_AREA))[0]
            ok = ok[ok > 0]
            if ok.size:
                f = _features(lab_b, ok, a, bg, th, rr0, cc0)
                f["level"] = "B"
                frames.append(f)
    if not frames:
        return None, n_valid_core, 0
    df = pd.concat(frames, ignore_index=True)
    core = (df.row >= r0) & (df.row < r0 + BLOCK) & (df.col >= c0) & (df.col < c0 + BLOCK)
    df = df[core & ((df.bg - df.a_min) >= CORE_DROP)].reset_index(drop=True)
    if df.empty:
        return None, n_valid_core, 0
    df["rel_mean"] = df.a_mean / df.bg.clip(lower=1)
    df["rel_min"] = df.a_min / df.bg.clip(lower=1)
    ri = np.clip(((df.row.values - rr0) // TEX_DS).astype(int), 0, h4 - 1)
    ci = np.clip(((df.col.values - cc0) // TEX_DS).astype(int), 0, w4 - 1)
    df["tex"] = tex4[ri, ci]
    n_cut = 0
    if len(df) > MAX_PROPS_BLOCK:
        keep = top_by_ztex(df, np.ones(len(df), bool), MAX_PROPS_BLOCK)
        n_cut = int(len(df) - keep.sum())
        df = df[keep].reset_index(drop=True)
    return df, n_valid_core, n_cut


def ztex(df):
    """Darkness x size relative to the local texture."""
    return ((df.bg - df.a_min) * np.sqrt(df.area_px) / np.maximum(df.tex, TEX_FLOOR)).values


def top_by_ztex(df, mask, k):
    """mask, narrowed to its k highest-ztex members (ties at the cut are kept)."""
    mask = np.asarray(mask, bool)
    if mask.sum() <= k:
        return mask
    z = ztex(df)
    return mask & (z >= np.sort(z[mask])[-k])


def crop_rule(df):
    drop = df.bg - df.a_min
    return ((drop >= CROP_MIN_DROP) | (drop * np.sqrt(df.area_px) >= CROP_MIN_SBASIC)).values


def wants_crop(df):
    return top_by_ztex(df, crop_rule(df), MAX_CROPS_BLOCK)


def cut_crops(buf, buf_r0, rows, cols):
    """CROP x CROP patches centred on tile (row, col) positions, cut from a band buffer starting at buf_r0."""
    h = CROP // 2
    out = np.zeros((len(rows), CROP, CROP), np.uint8)
    H, W = buf.shape
    for k, (r, c) in enumerate(zip(rows, cols)):
        rl, cl = int(round(r)) - buf_r0, int(round(c))
        y0, y1 = max(rl - h, 0), min(rl + h, H); x0, x1 = max(cl - h, 0), min(cl + h, W)
        out[k, y0 - (rl - h): y1 - (rl - h), x0 - (cl - h): x1 - (cl - h)] = buf[y0:y1, x0:x1]
    return out


def iter_bands(ds, chunk_rows=1024, on_chunk=None):
    """Read the tile top to bottom exactly once (one sequential read stream) and yield, for each band of
    BLOCK rows, (r0, buf_r0, buf) where buf holds rows [r0 - MARGIN, r0 + BLOCK + MARGIN) clipped to the tile.
    on_chunk() is called after every chunk_rows rows read (used to watch the drive)."""
    H, W = ds.height, ds.width
    buf = np.zeros((0, W), np.uint8)
    buf_r0 = 0
    next_row = 0
    for r0 in range(0, H, BLOCK):
        need_r0, need_r1 = max(r0 - MARGIN, 0), min(r0 + BLOCK + MARGIN, H)
        parts = [buf[need_r0 - buf_r0:]]
        while next_row < need_r1:
            n = min(chunk_rows, need_r1 - next_row)
            parts.append(ds.read(1, window=Window(0, next_row, W, n)))
            next_row += n
            if on_chunk:
                on_chunk(next_row)
        buf = np.concatenate(parts) if len(parts) > 1 else parts[0]
        buf_r0 = need_r0
        yield r0, buf_r0, buf
