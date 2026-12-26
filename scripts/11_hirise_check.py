"""HiRISE check of uncatalogued candidates: figures from outputs/<region>_hirise_check.csv.

How the check was done (Dec 7 2026):
- Candidates: the top 500 uncatalogued candidates (same selection as 08_candidates.py, saved in
  outputs/<region>_candidates_top500.csv); 21 of them sit inside existing HiRISE images (ODE footprints).
- HiRISE windows were read with src/marscaves/hiread.py, which fetches only the JPEG 2000 packets covering a
  window (about 3 MB per candidate instead of 275-674 MB per image), and saved as stretched PNGs in
  outputs/hirise/.
- The CTX mosaic and HiRISE disagree by 30-205 m here, so each CTX crop was matched to its HiRISE view by
  normalised cross-correlation first (offsets are in the CSV).
- Labels are calls by eye from the HiRISE views (pit = clear collapse pit, pit? = probable, bowl = pit or impact
  crater, can't tell; crater; shallow = shallow hollow; other; edge = not checkable). A shadow only shows a wall
  steeper than the sun's elevation, so shadows count as evidence only where the sun was high.

Writes outputs/figures/<region>_hirise_pairs.png (uncatalogued pits: CTX as the model saw it above, HiRISE below) and
outputs/figures/<region>_hirise_contact_sheet.png (all checked candidates with labels, for review).
HiRISE images: NASA/JPL-Caltech/UArizona (public domain). CTX: NASA/JPL/MSSS/Murray Lab.
Usage: python -I scripts/11_hirise_check.py --region arsia
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves.common import OUT, WORK  # noqa: E402

ORDER = [31, 167, 242, 340, 119, 293, 465]  # uncatalogued pits for the one-pager: clear first, then probable
PITS = ("pit", "pit?")


def ctx_crops(df):
    """The 64 x 64 px (320 m) crops stage 2 scored, keyed by rank."""
    out = {}
    for tile, g in df.groupby("tile"):
        d = WORK / tile
        meta = json.loads((d / "meta.json").read_text())
        crops = np.memmap(d / "crops.u8", dtype=np.uint8, mode="r", shape=(meta["n_crops"], 64, 64))
        p = pd.read_csv(d / "props.csv", usecols=["row", "col", "crop_idx"])
        p = p[p.crop_idx >= 0]
        dist, idx = cKDTree(p[["row", "col"]].values).query(g[["row", "col"]].values)
        if (dist > 0.5).any():
            raise SystemExit(f"{tile}: a candidate has no matching crop")
        for rk, i in zip(g["rank"], idx):
            out[int(rk)] = np.array(crops[int(p.crop_idx.values[i])])
    return out


def hirise_crop(r):
    a = np.array(Image.open(OUT / "hirise" / r.image).convert("L"))
    h = int(r.figure_width_m / r.image_m_per_px / 2)
    x, y = int(r.feature_x), int(r.feature_y)
    return a[max(0, y - h):y + h, max(0, x - h):x + h]


def pairs_figure(df, ctx, dst):
    rows = [df[df["rank"] == k].iloc[0] for k in ORDER]
    fig, axs = plt.subplots(2, len(rows), figsize=(7.4, 2.25))
    for j, r in enumerate(rows):
        axs[0, j].imshow(ctx[int(r["rank"])], cmap="gray", vmin=0, vmax=255, interpolation="bicubic")
        clear = r.label == "pit"
        axs[0, j].set_title(f"#{int(r['rank'])} · {'clear' if clear else 'probable'}", fontsize=7, pad=2,
                            fontweight="bold" if clear else None)
        axs[1, j].imshow(hirise_crop(r), cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
        size = str(r.size_m_hirise).replace("x", "×")
        km = f"{r.d_catalog_km:.0f}" if r.d_catalog_km >= 10 else f"{r.d_catalog_km:.1f}"
        axs[1, j].set_xlabel(f"{size} m, {km} km", fontsize=6.5, labelpad=2)
    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.93, bottom=0.075, wspace=0.05, hspace=0.05)
    fig.savefig(dst, dpi=300)
    plt.close(fig)


def contact_sheet(df, ctx, dst):
    ncol = 3
    nrow = int(np.ceil(len(df) / ncol))
    fig, axs = plt.subplots(nrow, 2 * ncol, figsize=(12, nrow * 2.75))
    for ax in axs.ravel():
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.985, bottom=0.03, wspace=0.06, hspace=0.62)
    for i, (_, r) in enumerate(df.sort_values("rank").iterrows()):
        a, b = axs[i // ncol, 2 * (i % ncol)], axs[i // ncol, 2 * (i % ncol) + 1]
        a.imshow(ctx[int(r["rank"])], cmap="gray", vmin=0, vmax=255)
        a.set_title(f"#{int(r['rank'])}: CTX, 320 m", fontsize=8)
        b.imshow(hirise_crop(r), cmap="gray", vmin=0, vmax=255)
        b.set_title(f"{r.label}: HiRISE, {r.figure_width_m:.0f} m", fontsize=8,
                    color="#9E3B26" if r.label in PITS else "black", fontweight="bold" if r.label in PITS else None)
        pa, pb = a.get_position(), b.get_position()
        note = (f"{r.note} [{r.hirise_obs}, {r.obs_date}; sun {r.sun_elev_deg:.0f} deg up; "
                f"{r.d_catalog_km:.1f} km from catalog]")
        fig.text((pa.x0 + pb.x1) / 2, pa.y0 - 0.004, "\n".join(textwrap.wrap(note, 70)), fontsize=6.3,
                 ha="center", va="top")
    fig.savefig(dst, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    args = ap.parse_args()
    df = pd.read_csv(OUT / f"{args.region}_hirise_check.csv")
    ctx = ctx_crops(df)
    pairs_figure(df, ctx, OUT / "figures" / f"{args.region}_hirise_pairs.png")
    contact_sheet(df, ctx, OUT / "figures" / f"{args.region}_hirise_contact_sheet.png")
    p = df[df.label.isin(PITS)]
    print(f"{len(df)} checked; {len(p)} pits ({int((df.label == 'pit').sum())} clear), "
          f"{int(p.note.str.contains('Catalogued').sum())} already catalogued; labels: "
          + ", ".join(f"{k} {v}" for k, v in df.label.value_counts().items()))


if __name__ == "__main__":
    main()
