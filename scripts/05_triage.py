"""Stage 2: rank stage-1 proposals with a small CNN trained on catalog matches, tile-held-out.

Pool: proposals that have a crop (see marscaves.detect.wants_crop).
Labels: for each catalog entry, the crop-pool proposal with the highest drop x sqrt(area) within R m is a
positive; crop-pool proposals more than 2 km from every catalog entry are negatives; the rest are unlabelled.
Folds: tiles are split into K groups balanced by catalog count; each proposal is scored by a model that never
saw its tile, so the curves from 04_evaluate.py are out-of-sample.
Input: the 64x64 crop divided by the proposal's local mean brightness, plus 9 shape/darkness/texture features.

Writes work/<tile>/triage.csv (crop_idx, triage) and work/models/triage_all.pt (trained on every tile).
Runs in the GPU venv: <wm-geometry>/.venv/Scripts/python -I scripts/05_triage.py --region arsia
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marscaves.common import WORK, load_catalog, load_region, xy_metres  # noqa: E402

FEATS = ["log_area", "elong", "fill", "rel_min", "rel_mean", "drop_rel", "th_rel", "log_tex", "drop_tex"]
TEX_FLOOR = 4.0  # as in marscaves.detect (imported here would pull in rasterio, which the GPU venv lacks)


class Net(nn.Module):
    def __init__(self, n_feat=len(FEATS)):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.b1, self.b2, self.b3, self.b4 = blk(1, 24), blk(24, 48), blk(48, 96), blk(96, 128)
        self.head = nn.Sequential(nn.Linear(128 + n_feat, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                  nn.Linear(64, 1))

    def forward(self, x, f):
        x = F.max_pool2d(self.b1(x), 2)   # 32
        x = F.max_pool2d(self.b2(x), 2)   # 16
        x = F.max_pool2d(self.b3(x), 2)   # 8
        x = self.b4(x).mean((2, 3))
        return self.head(torch.cat([x, f], 1)).squeeze(1)


def augment(x):
    k = np.random.randint(4)
    x = torch.rot90(x, k, (2, 3))
    if np.random.rand() < 0.5:
        x = torch.flip(x, (3,))
    g = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    return x * g


def load_region_pool(region, radius):
    reg = load_region(region)
    cat = load_catalog()
    frames, crops, tiles = [], [], []
    offset = 0
    for t in reg["tiles"]:
        d = WORK / t["name"]
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        df = pd.read_csv(d / "props.csv")
        df = df[df.crop_idx >= 0].copy()
        c = np.memmap(d / "crops.u8", dtype=np.uint8, mode="r", shape=(meta["n_crops"], 64, 64))
        df["tile"] = t["name"]
        df["g"] = df.crop_idx + offset
        offset += meta["n_crops"]
        frames.append(df)
        crops.append(c)
        n = int(((cat.lon >= t["lon0"]) & (cat.lon < t["lon0"] + 4) & (cat.lat >= t["lat0"]) &
                 (cat.lat < t["lat0"] + 4)).sum())
        tiles.append((t["name"], n))
    df = pd.concat(frames, ignore_index=True)
    drop = df.bg - df.a_min
    df["log_area"] = np.log(df.area_px)
    df["drop_rel"] = drop / df.bg.clip(lower=1)
    df["th_rel"] = df.th_max / df.bg.clip(lower=1)
    df["log_tex"] = np.log(df.tex.clip(lower=1))
    df["drop_tex"] = drop / df.tex.clip(lower=TEX_FLOOR)
    df["sbasic"] = drop * np.sqrt(df.area_px)
    df["x"], df["y"] = xy_metres(df.lon.values, df.lat.values)
    # labels
    from scipy.spatial import cKDTree
    names = {n for n, _ in tiles}
    reg_t = [t for t in reg["tiles"] if t["name"] in names]
    m = np.zeros(len(cat), bool)
    for t in reg_t:
        m |= (cat.lon >= t["lon0"]) & (cat.lon < t["lon0"] + 4) & (cat.lat >= t["lat0"]) & (cat.lat < t["lat0"] + 4)
    cat = cat[m].reset_index(drop=True)
    cx, cy = xy_metres(cat.lon.values, cat.lat.values)
    tree = cKDTree(np.c_[df.x, df.y])
    df["label"] = -1
    pos = set()
    for idx in tree.query_ball_point(np.c_[cx, cy], radius):
        if idx:
            pos.add(df.index[idx][np.argmax(df.sbasic.values[idx])])
    d_cat, _ = cKDTree(np.c_[cx, cy]).query(np.c_[df.x, df.y])
    df.loc[d_cat > 2000, "label"] = 0
    df.loc[list(pos), "label"] = 1
    return df, crops, tiles


def get_batch(df_rows, crops_list, offsets, device):
    xs = []
    for g in df_rows.g.values:
        k = np.searchsorted(offsets, g, side="right") - 1
        xs.append(crops_list[k][g - offsets[k]])
    x = torch.from_numpy(np.stack(xs).astype(np.float32)).to(device).unsqueeze(1)
    x = x / torch.from_numpy(df_rows.bg.values.astype(np.float32)).to(device).clamp(min=1).view(-1, 1, 1, 1)
    f = torch.from_numpy(df_rows[FEATS].values.astype(np.float32)).to(device)
    return x, f


def train(df_tr, crops_list, offsets, device, steps, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    pos, neg = df_tr[df_tr.label == 1], df_tr[df_tr.label == 0]
    net.train()
    for step in range(steps):
        b = pd.concat([pos.sample(96, replace=True), neg.sample(160)])
        x, f = get_batch(b, crops_list, offsets, device)
        y = torch.from_numpy((b.label.values == 1).astype(np.float32)).to(device)
        loss = F.binary_cross_entropy_with_logits(net(augment(x), f), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


@torch.no_grad()
def predict(net, df_rows, crops_list, offsets, device, bs=4096):
    net.eval()
    out = np.empty(len(df_rows), np.float32)
    for i in range(0, len(df_rows), bs):
        b = df_rows.iloc[i:i + bs]
        x, f = get_batch(b, crops_list, offsets, device)
        # average over the 8 rotations/flips
        s = 0
        for k in range(4):
            for fl in (False, True):
                xx = torch.rot90(x, k, (2, 3))
                if fl:
                    xx = torch.flip(xx, (3,))
                s = s + net(xx, f)
        out[i:i + bs] = (s / 8).float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--radius", type=float, default=500)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    df, crops_list, tiles = load_region_pool(args.region, args.radius)
    offsets = np.cumsum([0] + [len(c) for c in crops_list[:-1]])
    print(f"{len(tiles)} tiles, pool {len(df):,}, positives {int((df.label == 1).sum())}, "
          f"negatives {int((df.label == 0).sum()):,}", flush=True)
    # folds balanced by catalog count (greedy)
    k = min(args.folds, len(tiles))
    load = [0] * k
    fold_of = {}
    for name, n in sorted(tiles, key=lambda t: -t[1]):
        j = int(np.argmin(load)); fold_of[name] = j; load[j] += n
    df["fold"] = df.tile.map(fold_of)
    df["triage"] = np.nan
    for j in range(k):
        tr, te = df[df.fold != j], df[df.fold == j]
        if (tr.label == 1).sum() < 20:
            print(f"fold {j}: too few positives to train, skipped", flush=True)
            continue
        net = train(tr[tr.label >= 0], crops_list, offsets, device, args.steps, args.seed + j)
        df.loc[te.index, "triage"] = predict(net, te, crops_list, offsets, device)
        print(f"fold {j}: held out {sorted(te.tile.unique())}, {time.time() - t0:.0f}s", flush=True)
    for name, _ in tiles:
        sub = df[df.tile == name]
        sub[["crop_idx", "triage"]].to_csv(WORK / name / "triage.csv", index=False, float_format="%.4f")
    net = train(df[df.label >= 0], crops_list, offsets, device, args.steps, args.seed + 99)
    (WORK / "models").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "feats": FEATS, "radius": args.radius,
                "tiles": [n for n, _ in tiles]}, WORK / "models" / "triage_all.pt")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
