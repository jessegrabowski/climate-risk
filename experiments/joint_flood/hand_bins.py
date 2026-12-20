"""Diagnostic (a) for the real-fit ridge (16 Dec 2026, coordinator): do the real flooded pixel-looks pile into the lowest HAND band, compared with simulated sets 25 and 27, and why?
Saved data only, no model, no fit. Run under a 1 GB cap:
  systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0 pixi run python -u -I experiments/joint_flood/hand_bins.py
Part 1: per landmass unit and country, share of flooded pixel-looks and of pixel-views in HAND bin 0 (HAND = 0, q = 1 for any slope), bin 1, and bins 0-1
(the first terrain-curve segment), plus the flooded rate in bin 0 relative to bins 2-9. Real records against sets 25 and 27.
Part 2 (Thailand and Viet Nam, pixel level): which pixels form bin 0 (HAND exactly 0?), how many of them touch masked water (JRC permanent water or pixels flooded in
at least half their looks, both removed from the tables), and whether districts whose bin-0 pixels touch masked water more have a higher bin-0 flooded rate.
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import simulate as sim

FF = Path("data/processed/fine_flood")
g = sim.geometry()
r = pickle.loads(Path("data/processed/joint_flood/records_sea.pkl").read_bytes())
views = g["views"].astype(float)
names = [str(x) for x in g["unit_names"]]


def bands(K):
    out = {}
    for u in np.unique(g["unit"][g["n_obs"] >= 1]):
        m = (g["unit"] == u) & (g["n_obs"] >= 1)
        k, v = K[m].sum(0), views[m].sum(0)
        if k.sum() == 0:
            continue
        rate = k / np.maximum(v, 1)
        out[names[u]] = dict(flooded_looks=int(k.sum()), bin0_share_flooded=round(float(k[0] / k.sum()), 3), bin0_share_views=round(float(v[0] / v.sum()), 3),
                             bin1_share_flooded=round(float(k[1] / k.sum()), 3), bins01_share_flooded=round(float(k[:2].sum() / k.sum()), 3),
                             bins01_share_views=round(float(v[:2].sum() / v.sum()), 3), rate_bin0_over_bins2_9=round(float(rate[0] / max(k[2:10].sum() / v[2:10].sum(), 1e-12)), 1))
    return out


OLD = Path("results/2026-12-13-joint-flood/real/hand_bins.json")
res = json.loads(OLD.read_text()) if OLD.exists() else dict(real=bands(r["K"].astype(float)))  # part 1 kept from the first run
for s in [x for x in (25, 27) if f"set{x}" not in res]:
    _, d, _ = sim.simulate(g, s)
    res[f"set{s}"] = bands(d["K"].astype(float))
    del d
res["country_of_unit"] = {names[u]: str(g["isos"][g["c"][np.flatnonzero(g["unit"] == u)[0]]]) for u in np.unique(g["unit"][g["n_obs"] >= 1])}
print(json.dumps(res, indent=1), flush=True)


def pixel_part(stem):
    t = np.load(FF / f"abs2_tables_{stem}.npz")
    use = t["use"].astype(bool)
    wet = t["persistent_or_permanent"].astype(bool)  # JRC permanent water | flooded in >= half its looks; both removed from the tables
    hand = np.load(FF / f"{stem}_terrain_250m.npz")["hand_m"].astype("float32")
    x = np.log1p(np.clip(np.where(use, hand, np.nan), 0, None))
    del hand
    edges = np.quantile(x[use][::17], np.linspace(0, 1, 41))  # as abs_prob_v2.build_tables
    edges[0], edges[-1] = -1.0, 1e9
    bin_id = (np.searchsorted(edges, np.nan_to_num(x), side="right") - 1).clip(0, 39)  # exactly as abs_prob_v2.build_tables
    L = int(bin_id[use].min())  # lowest occupied bin (1 when the lower edges tie at HAND = 0)
    b0 = use & (bin_id == L)
    del bin_id
    zero = use & (x == 0)
    near = wet.copy()  # 8-neighbour dilation by one pixel (250 m)
    near[1:, :] |= wet[:-1, :]
    near[:-1, :] |= wet[1:, :]
    near[:, 1:] |= wet[:, :-1]
    near[:, :-1] |= wet[:, 1:]
    near[1:, 1:] |= wet[:-1, :-1]
    near[:-1, :-1] |= wet[1:, 1:]
    near[1:, :-1] |= wet[:-1, 1:]
    near[:-1, 1:] |= wet[1:, :-1]
    near &= ~wet
    within2 = near.copy()  # two pixels (500 m)
    w = near | wet
    within2[1:, :] |= w[:-1, :]
    within2[:-1, :] |= w[1:, :]
    within2[:, 1:] |= w[:, :-1]
    within2[:, :-1] |= w[:, 1:]
    within2 &= ~wet
    dist = np.load(FF / f"pixel_index_{stem}.npz")["district"].astype(np.int64)
    n = int(dist.max()) + 1
    nb0 = np.bincount(dist[b0], minlength=n)
    near_share_d = np.bincount(dist[b0 & near], minlength=n) / np.maximum(nb0, 1)
    out = dict(lowest_bin=L, edges_hand_m=np.expm1(edges[1:4]).round(3).tolist(), use_pixels=int(use.sum()), bin0_pixels=int(b0.sum()), bin0_share_of_use=round(float(b0.mean() / use.mean()), 4),
               bin0_hand_exactly_0=round(float((b0 & zero).sum() / max(b0.sum(), 1)), 3), masked_water_pixels=int(wet.sum()),
               bin0_touching_masked_water=round(float((b0 & near).sum() / max(b0.sum(), 1)), 3), other_bins_touching_masked_water=round(float((use & ~b0 & near).sum() / max((use & ~b0).sum(), 1)), 3),
               bin0_within_500m=round(float((b0 & within2).sum() / max(b0.sum(), 1)), 3), other_within_500m=round(float((use & ~b0 & within2).sum() / max((use & ~b0).sum(), 1)), 3))
    # district level: bin-0 flooded rate relative to bins 2-9, against the share of bin-0 pixels touching masked water
    obs, flo = t["obs"].astype(float), t["flo"].astype(float)
    rel = (flo[:, L] / np.maximum(obs[:, L], 1)) / np.maximum(flo[:, L + 1 : L + 9].sum(1) / np.maximum(obs[:, L + 1 : L + 9].sum(1), 1), 1e-9)
    ok = (obs[:, L] >= 200) & (flo[:, L + 1 : L + 9].sum(1) >= 5) & (nb0[: len(rel)] >= 20)
    if ok.sum() > 5:
        lr = np.log(np.maximum(rel[ok], 1e-3))
        ns = near_share_d[: len(rel)][ok]
        out["districts_used"] = int(ok.sum())
        out["spearman_logrel_vs_touching"] = round(float(np.corrcoef(np.argsort(np.argsort(lr)), np.argsort(np.argsort(ns)))[0, 1]), 3)
        hi = ns >= np.median(ns)
        out["median_rate_ratio_bin0_touching_high_vs_low"] = [round(float(np.exp(np.median(lr[hi]))), 1), round(float(np.exp(np.median(lr[~hi]))), 1)]
    return out


res["pixels"] = {}
for stem in ("tha", "vnm"):
    res["pixels"][stem] = pixel_part(stem)
    print(stem, json.dumps(res["pixels"][stem]), flush=True)
Path("results/2026-12-13-joint-flood/real/hand_bins.json").write_text(json.dumps(res, indent=1))
