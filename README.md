# Mars cave search

Find candidate cave entrances (pits and lava-tube skylights) in the global CTX mosaic of Mars, test the finder
against the Mars Global Cave Candidate Catalog, and flag the candidates HiRISE has never imaged.

First test region: Arsia Mons and its flanks (Tharsis), 16 CTX mosaic tiles (lon 128–112° W, lat 16° S–0°),
5 m/px.

**First results (Arsia Mons, 0.6% of Mars):**
- On tiles it never trained on, the model finds **50% of the 504 catalogued cave candidates** while keeping one
  detection per 371 km². The same detector at random points scores 0.2%.
- HiRISE has already photographed 21 of its top 500 candidates outside the catalog. By eye, **7 look like collapse
  pits the catalog doesn't list** (3 clear, 4 probable; first calls, pending review).

**Corrected on December 27, 2026.** Four mistakes in the code changed some numbers on this page. The main result
barely moved: see [Corrections](#corrections-december-27-2026).

![Uncatalogued pits: CTX as the model saw it, and HiRISE](outputs/figures/arsia_hirise_pairs.png)

*Top: CTX at 5 m/px as the model saw it (320 m across). Bottom: HiRISE after matching (the two disagree by
30–205 m), with size and distance to the nearest catalog entry.*

## Results: Arsia Mons

- **Region:** 16 CTX mosaic tiles, 885,422 km² of ground with valid imagery, at 5 m/px.
- **Ground truth:** the 504 Mars Global Cave Candidate Catalog (MGC3) entries in the region.
- **Scoring:** every learned score below comes from a model that never saw the tile it scored.

![Operating curves](outputs/figures/arsia_curves.png)

| Detections kept, per 100 km² | Detections over the region | Catalog entries found | Random points hit (chance) |
|---|---|---|---|
| 0.1 | 849 | 34% | 0.06% |
| 0.3 | 2,388 | 50% | 0.17% |
| 1 | 8,705 | 63% | 0.72% |
| 3 | 24,501 | 71% | 2.01% |
| 10 | 78,485 | 77% | 5.97% |

- **Classical scores alone are weak at small budgets.** None finds more than 4% of catalog entries at 1 detection per 100 km², or more than 27% at 10 (darkness alone does best at those budgets; the texture score only below about 1). Arsia's rough lava and ridged deposits are full of dark, pit-sized shadows. Stage 1 still has a proposal within 500 m of 98% of catalog entries, so it works as a candidate generator; the CNN does the separating.
- **The result holds across folds.** At 1 detection per 100 km², the four held-out folds find 65%, 76%, 59% and 50% of their catalog entries, with chance at 0.4–1.3%.
- **It agrees with the catalog's own confidence ranking.** At 1 detection per 100 km² it finds:

  | Priority | Found |
  |---|---|
  | 0 (already imaged by HiRISE) | 80% |
  | 1 (highest targeting priority) | 72% |
  | 2 | 61% |
  | 3 (most ambiguous) | 49% |

  | Type | n | Found |
  |---|---|---|
  | Lava-tube skylights | 272 | 68% |
  | Atypical pit craters | 85 | 66% |
  | Small rimless pits | 73 | 75% |
  | Pinholes | 31 | 23% |
- **HiRISE coverage is thin.** 351 of the 504 catalog entries (70%) lie outside every HiRISE footprint.

**New candidates** (`outputs/arsia_new_candidates.csv`, 60 rows): proposals more than 1 km from every catalog entry, ranked by triage score, with chains within 300 m grouped.
- 55 of the 60 have never been imaged by HiRISE.
- They lie a median 20 km from the nearest catalog entry, and 31 are more than 20 km away. Seven are within 5 km and probably extend known pit chains.
- Their dark areas are typically 25–60 m across (median 40 m).
- Five already sit inside HiRISE images (ranks 8, 11, 22, 24, 31); see the HiRISE check below.

![Top 30 candidates](outputs/figures/arsia_candidates_gallery.png)

![Map](outputs/figures/arsia_map.png)

`outputs/figures/arsia_catalog_gallery.png` shows catalog entries found and missed at the 50%-recall threshold. About half of the sampled misses show no pit at CTX mosaic resolution. The rest are small or subtle pits that the model scored too low.

### HiRISE check of the top 500 (Dec 7 2026)

`outputs/arsia_candidates_top500.csv` holds the top 500 uncatalogued candidates (the same selection as
`08_candidates.py`: more than 1 km from every catalog entry, at least 300 m apart). 21 of them sit inside existing
HiRISE images. Each was read with `src/marscaves/hiread.py`, which fetches only the JPEG 2000 packets covering a
window: 1.3–5 MB a candidate instead of 275–674 MB an image, roughly 70 MB in all. Each CTX crop was then matched
to its HiRISE view by normalised cross-correlation (the two disagree by 30–205 m, mostly north–south) and labelled by
eye. Labels, offsets, image targets and notes are in `outputs/arsia_hirise_check.csv`; every pair is on
`outputs/figures/arsia_hirise_contact_sheet.png`.

| Label | n | Ranks |
|---|---|---|
| Clear collapse pit | 4 | 8 (catalogued as APC072, but listed 2.9 km north), 31, 167, 242 |
| Probable pit | 4 | 119, 293, 340, 465 |
| Pit or impact crater, can't tell | 4 | 77, 210, 468, 473 |
| Impact crater | 2 | 174, 248 |
| Shallow hollow | 5 | 11, 22, 24, 279, 467 |
| Trough segment | 1 | 216 |
| At an image edge, not checkable | 1 | 241 |

- **7 pits are not in the catalog** (3 clear, 4 probable). Ranks 119, 293 and 465 sit in images aimed at
  something else (a lava channel, a flow contact, a terrain sample). The other four sit in images aimed at pits,
  so the HiRISE team may know them.
- **None of the 7 is a mislocated catalog entry.** The nearest entries to ranks 31 and 340 (10.8 and 13.5 km
  away) are detected at their own listed spots. The nearest to rank 242 (APC101–103, 3.5–3.8 km) are 375–520 m
  pits, and the 2 km HiRISE view around 242 has none. Ranks 119, 167, 293 and 465 have no entry within 15 km.
- **This is not a random sample.** HiRISE aims at interesting spots, so report counts, not a precision rate.
- **The labels are first calls by eye** (Dec 7), pending review. A shadow only shows a wall steeper than the sun's
  elevation, so shadows count as evidence only where the sun was high (51–59° for ranks 8–31, mostly 29–38° for
  the rest).

Known issues:
- Some large catalogued pits score low at their listed positions (APC101–103, 375–520 m, near rank 242). Either
  the 320 m crop is too small for them or their positions are off; not yet checked.
- Mosaic data gaps with straight, pixel-aligned edges are filtered out (`scripts/05b_artifacts.py`; 934 crops). Rank 45 is probably a seam between CTX strips whose values are dark but not flat, which the filter misses. The filter also removes 2–3 real pits near catalog entries whose clipped shadows happen to be boxy.
- The per-block caps cut 28 million weak proposals in ridged terrain. The 98% stage-1 recall shows they cost little.

## How it works

1. **Stage 1: classical proposals** (`scripts/03_proposals.py`, `src/marscaves/detect.py`). Nothing here is
   trained on the catalog.
   - Local background: mean brightness over a 101 px (~500 m) box.
   - A pixel is dark if it is at most 65% of the local mean and at least 25 DN below it. Dark pixels are
     grouped into connected components, with a stricter 35% level inside dark regions too big to be an entrance.
   - Each component gets shape and darkness features: area, elongation, fill, circularity, darkest pixel,
     black top-hat, and the local texture (mean |image − local mean| over ~1 km).
   - Scores: `drop` (local mean − darkest pixel), `sbasic` = drop × √area, `disk` = sbasic × fill, and
     `ztex` = sbasic / texture, which asks how dark and large a component is for its surroundings.
   - Per-block caps (5,000 proposals and 600 image crops per 4096 px block, highest `ztex` first). Without
     them, wind-ridged terrain floods the output: every ridge casts a shadow. The cut counts are recorded in
     each tile's `meta.json`.
   - The deepest shadows are clipped to 0 by the mosaic stretch, the same value as NoData, so only zero
     regions at least 61 px across count as NoData.
2. **Stage 2: learned triage** (`scripts/05_triage.py`). A small CNN looks at a 64×64 crop (320 m) of each
   cropped proposal plus 9 shape, darkness and texture features.
   - Positives: the best proposal within 500 m of each catalog entry.
   - Negatives: proposals more than 2 km from every catalog entry.
   - Tiles are split into 4 folds balanced by catalog count, and each proposal is scored by a model that never
     saw its tile.
   - Mosaic artifacts (`scripts/05b_artifacts.py`): data gaps whose flat dark values have straight,
     pixel-aligned, rectilinear edges lose their triage score.
3. **Evaluation** (`scripts/04_evaluate.py`). Recall is the share of catalog entries with a kept detection
   within 500 m, plotted against detections kept per 100 km².
   - The radius is wide because catalog positions can be several hundred metres off. Wide circles in busy
     terrain catch something by luck, so the same detector is also scored at 100,000 random points spread over
     the region, at least 2 km from any catalog entry (the chance curve).
4. **HiRISE coverage** (`scripts/06_hirise.py`, `src/marscaves/hirise.py`). HiRISE RDR footprints come from
   the PDS Orbital Data Explorer. Each candidate is checked: has HiRISE (0.25–0.5 m/px) ever imaged it?
5. **Candidates** (`scripts/08_candidates.py`). These are proposals more than 1 km from every catalog entry,
   ranked by their out-of-fold triage score. Chains of pits within 300 m are grouped. Context views are
   800 m wide.
6. **HiRISE check** (`scripts/11a_hirise_fetch.py`, `src/marscaves/hiread.py`, `scripts/11_hirise_check.py`).
   Each HiRISE RDR is one JPEG 2000 tile with packet lengths in PLT markers, and the server accepts byte
   ranges. `hiread.py` reads the headers, works out which packets cover a window (with a margin at each
   resolution level), fetches just those byte ranges, writes a valid codestream with empty packets elsewhere,
   and decodes it with rasterio. Pixel positions come from the PDS label's equirectangular projection
   keywords, with the radius the label gives for that image. `11_hirise_check.py` turns the labelled CSV into the
   pairs figure above and the contact sheet.

## Data

| Data | Source | Notes |
|---|---|---|
| CTX mosaic | Murray Lab Global CTX Mosaic of Mars, V1.0 (Dickson, Ehlmann, Kerber & Fassett 2024, *Earth and Space Science* 11, e2024EA003555, doi:10.1029/2024EA003555); tiles from murray-lab.caltech.edu/CTX | 4°×4° tiles, ~2 GB each, 8-bit, 0 = NoData, equirectangular (planetocentric). The lab asks users to download one tile at a time, which `03_proposals.py` does. |
| Cave catalog | Mars Global Cave Candidate Catalog (MGC3) v1.0, G. E. Cushing, NASA PDS bundle `urn:nasa:pds:mars_mro.odyssey_multi_cavecatalog_cushing_2016`, via USGS Astrogeology | 1,062 candidates from CTX, with type codes and a confidence priority. 504 fall in the Arsia block. Use `miscellaneous/Mars_Cave_Catalog_shapefile.csv`: the header of the main data CSV is misaligned. |
| HiRISE footprints | PDS Orbital Data Explorer REST API (oderest.rsl.wustl.edu), RDR products | Cached per region. |

Raw data stays out of the repository. Tiles go under `MARS_CAVE_DATA_DIR`, and detections, crops and the catalog
under `MARS_CAVE_WORK_DIR`. Both default to `data/` inside the repository (git-ignored). A git-ignored
`config/paths.local.json` with `data_dir` and `work_dir` keys sets them without environment variables. The
16-tile Arsia run downloaded about 30 GB of tiles (~2 GB each) and wrote 5.3 GB of work files.
Mars coordinates are not sensitive, so candidate lists can be shared.

## Running it

Two Python environments are used: a CPU one (`requests numpy scipy pandas rasterio shapely matplotlib`) and a
GPU one with `torch` for stage 2. Always run with `-I`; the scripts add `src` to the path themselves.

```
python -I scripts/02_fetch_tiles.py                  # cave catalog (1.8 MB)
python -I scripts/03_proposals.py --region arsia     # fetches tiles one at a time (~2 GB each), runs stage 1
python -I scripts/06_hirise.py --region arsia        # HiRISE footprints
python -I scripts/05_triage.py --region arsia        # stage 2 (GPU environment)
python -I scripts/05b_artifacts.py --region arsia    # flag mosaic data gaps in the crop pool
python -I scripts/04_evaluate.py --region arsia      # curves for drop, sbasic, disk, ztex, triage
python -I scripts/07_figures.py --region arsia       # outputs/figures/arsia_curves.png
python -I scripts/08_candidates.py --region arsia    # outputs/arsia_new_candidates.csv + galleries
python -I scripts/09_map.py --region arsia           # outputs/figures/arsia_map.png
python -I scripts/11a_hirise_fetch.py --region arsia --ranks 77,119  # HiRISE windows (~3 MB a candidate)
python -I scripts/11_hirise_check.py --region arsia  # pairs figure + contact sheet from arsia_hirise_check.csv
python tests/known_answers.py                        # small cases with a known answer; needs no data
```

`arsia_hirise_check.csv` is written by hand from the fetched views (labels, sizes, notes, crop centres); the
curated views are kept in `outputs/hirise/`. HiRISE images: NASA/JPL-Caltech/UArizona (public domain).

`01_check_tiles.py` checks extracted tiles against the CRC-32 stored in their zip. `03_proposals.py` watches the
Windows System log for USB resets and disk errors while it reads or writes the external drive, and stops at
the first sign of trouble (`src/marscaves/diskwatch.py`).

Regions are defined in `config/regions.json`.

## Corrections (December 27, 2026)

The first version of this project (up to commit cf71fca, December 16) had four mistakes. The main result
still holds: at 0.3 detections per 100 km² the model finds 251 of the 504 entries (253 before), against 0.17% at
random points (0.20% before). The candidate lists hold the same 60 and 500 places.

| Mistake | What was wrong | Before | Now |
|---|---|---|---|
| Area | Map pixels were counted as 25 m² everywhere. On the ground they get narrower away from the equator. | 897,037 km² | 885,422 km² |
| Distances | Positions were turned into metres in a way that moved a point sideways when it moved north. | 1,000 m came out as 739–1,354 m | within 1 cm up to 10 km |
| Random points | All points of a round were drawn in one tile. | 4,000 points in 2 of the 16 tiles | 100,000 points over all 16 |
| HiRISE positions | Every image was read with the radius of Mars at the equator. HiRISE uses the local radius at the projection's centre latitude. | up to 660 m off; CTX and HiRISE seemed to disagree by 30–665 m | they disagree by 30–205 m, about 140 m of it north–south |

- The first two were found by running each step on a small case with a known answer. That check missed the last two;
  they turned up later, while the first two were being corrected. `tests/known_answers.py` now has a case for each.
- Pit labels are unchanged, because every image was matched by its picture. Two pits (ranks 242 and 340) had to be
  searched for by hand over a wider view mainly because their positions were off.
- The model was trained with labels chosen by the old distances and has **not** been retrained.
- The corrected HiRISE offsets in `outputs/arsia_hirise_check.csv` were worked out from each image's latitude band,
  without reading the image labels again.
- Pit sizes are measured on the map, so they are up to 2% too large at 16° S. This was not changed.

## Caveats

- The catalog is the only ground truth, and it is incomplete and imperfect. Positions can be off by several
  hundred metres (APC072 by 3 km), and many entries are low-confidence. "Recall" means agreement with the
  catalog.
- A candidate is a dark, pit-like feature in 5 m/px imagery, nothing more. Only a HiRISE image can tell a
  cave entrance from a shadowed crater or a dark boulder. Uncovered candidates can be suggested for imaging
  through HiWish.
- Stage-2 negatives include any real but uncatalogued pits, which makes the triage scores conservative.
