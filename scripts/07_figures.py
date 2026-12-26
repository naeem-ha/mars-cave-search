"""Operating curves: share of catalog entries found vs detections per 100 km^2, with chance curves.

Reads outputs/<region>_<score>_metrics.json from 04_evaluate.py. Saves outputs/figures/<region>_curves.png.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves.common import OUT  # noqa: E402

LABELS = {
    "drop": ("Darkness only (classical)", "#7a7a7a"),
    "sbasic": ("Darkness x size (classical)", "#1f77b4"),
    "ztex": ("Darkness x size / local texture (classical)", "#2ca02c"),
    "triage": ("Learned triage (CNN, tiles held out)", "#d62728"),
}


def pareto(rows, key):
    """Best value of `key` reachable at each detection density (sorted by density)."""
    out, best = [], -1.0
    for x, y in sorted((r["all_per_100km2"], r[key]) for r in rows):
        if y > best:
            out.append((x, y))
            best = y
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    args = ap.parse_args()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    meta = None
    for score, (label, color) in LABELS.items():
        p = OUT / f"{args.region}_{score}_metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        meta = m
        rows = [r for r in m["operating_curve"] if r["all_per_100km2"] > 0]
        f = pareto(rows, "recall")
        if f:
            xs, ys = zip(*f)
            ax.plot(xs, ys, color=color, lw=1.8, marker="o", ms=3, label=label)
        ch = sorted((r["all_per_100km2"], r["chance"]) for r in rows)
        if ch:
            xs, ys = zip(*ch)
            ax.plot(xs, ys, color=color, lw=1, ls="--", alpha=0.7)
    if meta is None:
        raise SystemExit("no metrics")
    ax.plot([], [], color="k", ls="--", lw=1, label="same detector at random points (chance)")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Detections kept, per 100 km² (log scale)")
    ax.set_ylabel(f"Share of the {meta['n_catalog']} catalog entries found")
    ax.set_title(f"Arsia Mons, Mars: CTX mosaic (5 m/px), {meta['ground_km2']:,.0f} km², "
                 f"match radius {meta['radius_m']:.0f} m", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    out = OUT / "figures" / f"{args.region}_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
