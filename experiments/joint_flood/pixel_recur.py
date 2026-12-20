"""Recurrence of flooded pixels in the lowest HAND band, Thailand and Viet Nam (16 Dec 2026, coordinator's assessment; saved data only, no model).
For every usable pixel (the tables' mask: permanent water and pixels flooded in at least half of >= 4 looks already removed): how many satellite events saw it,
and in how many it was flooded. Reports the share of flooded looks, lowest band (bins 0-1) against the rest, by the pixel's flooded share (k/o), and by GSW occurrence.
The simulator has no pixel level (flooded looks are drawn per district and bin, independently across events), so the simulated counterpart is "no recurrence beyond
the district rate"; that is stated, not computed.
Usage (scheduler): pixi run python -u -I experiments/joint_flood/pixel_recur.py 27   (30: every SEA unit, recur_all.json, 17 Dec)
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("experiments/fine_flood").resolve()))
import absolute_probability_country as apc
import common as c

FF = Path("data/processed/fine_flood")
OUT = Path("results/2026-12-13-joint-flood/real/recur.json")
CLASSES = [(0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.01)]


def unit(stem):
    idx = np.load(FF / f"pixel_index_{stem}.npz")
    ox, oy = (float(v) for v in idx["origin"])
    ny, nx = idx["district"].shape
    del idx
    use = np.load(FF / f"abs2_tables_{stem}.npz")["use"].astype(bool)
    hand = np.load(FF / ("laos_terrain_250m.npz" if stem == "lao" else f"{stem}_terrain_250m.npz"))["hand_m"]
    x = np.log1p(np.clip(np.where(use, hand, np.nan), 0, None)).astype("float32")
    del hand
    edges = np.quantile(x[use][::17], np.linspace(0, 1, 41))
    edges[0], edges[-1] = -1.0, 1e9
    low = use & ((np.searchsorted(edges, np.nan_to_num(x), side="right") - 1).clip(0, 39) <= 1)
    del x
    o = np.zeros((ny, nx), "int16")
    k = np.zeros((ny, nx), "int16")
    for e in c.gfd_events():
        band = apc.read_event(e["paths"], ox, oy, (ny, nx))
        if band is None:
            continue
        fl = band["flooded"]
        seen = np.isfinite(fl) & (band["clear_views"] > 0) & use
        hit = seen & (fl > 0)
        del band, fl
        if hit.sum() < apc.MIN_PIXELS:
            continue
        o += seen
        k += hit
    occ_f = Path("data/processed/joint_flood") / f"gsw_occ_{stem}.npz"
    occ = np.load(occ_f)["occ"] if occ_f.exists() else None
    share = np.where(o > 0, k / np.maximum(o, 1), 0.0)
    out = {}
    for nm, m in (("lowest_band", low), ("other_bins", use & ~low)):
        kk = k[m].astype(float)
        sh, oo = share[m], o[m]
        r = dict(flooded_looks=int(kk.sum()), pixels_ever_flooded=int((kk > 0).sum()), median_looks_per_pixel=float(np.median(oo)))
        r["share_of_flooded_looks_by_pixel_flooded_share"] = {f"{a:.2f}-{min(b, 1):.2f}": round(float(kk[(sh > a if a > 0 else sh >= 0) & (sh <= b)].sum() / max(kk.sum(), 1)), 3) for a, b in CLASSES}
        r["share_flooded_looks_on_pixels_flooded_in_over_25pct_of_their_looks"] = round(float(kk[sh > 0.25].sum() / max(kk.sum(), 1)), 3)
        if occ is not None:
            r["share_flooded_looks_on_gsw_occ5"] = round(float(kk[occ[m] >= 5].sum() / max(kk.sum(), 1)), 3)
            r["mean_pixel_flooded_share_gsw5_vs_not"] = [round(float(sh[(occ[m] >= 5) & (oo > 0)].mean()), 3), round(float(sh[(occ[m] < 5) & (oo > 0)].mean()), 3)]
        out[nm] = r
    return out


SET = int(sys.argv[1]) if len(sys.argv) > 1 else 27  # 17 Dec: 30 = every SEA unit (targets for simulated set 30); 27 = Thailand and Viet Nam (16 Dec)
STEMS = ("tha", "vnm") if SET == 27 else ("lao", "khm", "vnm", "tha", "mmr", "mys_u0", "mys_u1", "phl_u0", "phl_u1", "idn_u0", "idn_u1", "idn_u2", "idn_u3", "tls")
if SET != 27:
    OUT = OUT.with_name("recur_all.json")
res = {}
for s_ in STEMS:
    res[s_] = unit(s_)
    print(s_, json.dumps({b: res[s_][b]["share_flooded_looks_on_pixels_flooded_in_over_25pct_of_their_looks"] for b in res[s_]}), flush=True)
print(json.dumps(res, indent=1), flush=True)
OUT.write_text(json.dumps(res, indent=1))
Path(f"results/2026-12-13-joint-flood/sim/fit_check_{SET}_recur.json").write_text(json.dumps(res, indent=1))  # the scheduler's done marker
