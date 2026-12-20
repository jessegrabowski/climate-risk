"""Part 2 test (iii), Algeria map (10 Dec). For DZA_W and DZA_E: annual flood chance per pixel (median over 60 posterior draws; lambda = events / 19 years) with and without the field.
Target districts: no footprint (gap) and people per km2 below the 10th percentile of Algeria's districts. A "new high-chance patch" = a connected set (8-neighbour) of pixels in those districts
that is above the display threshold (0.5% per year) with the field and not without, covering at least 1 km2 (reading fixed before the run; the strict reading, any pixel, is also printed).
Pass = no such patch. Usage: pixi run python -I experiments/gp_part2/part2_algeria.py. Output: results/2026-12-10-gp-district-field/part2/part2_test_iii.csv
"""

import sys

import numpy as np
import pandas as pd

from scipy import ndimage

sys.path.insert(0, "experiments/gp_part2")
sys.path.insert(0, "experiments/fine_flood")
import abs_prob_v2 as v2
import common as c
import hier_fit as hf
import part2_eval as pe
import prep_units as prep

THR, DRAWS, MIN_KM2 = 0.005, 60, 1.0
ISO_UNITS = ("DZA_W", "DZA_E")


def main() -> None:
    z = hf.load()
    draws = {v: pe.full_draws(z, v, DRAWS) for v in ("nofield", "field")}
    names = list(z["unit_names"])
    rng = np.random.default_rng(20261210)
    # district density over all Algerian districts
    dens, rows_by_unit = {}, {}
    for unit in ISO_UNITS:
        u = names.index(unit)
        e = np.load(pe.fcr.OUT / f"pixel_exposure_{unit.lower()}.npz")
        n = int(z["local"].max()) + 2
        pop = np.bincount(e["district"].ravel().astype(int), weights=e["population"].ravel().astype("float64"), minlength=n)
        area = np.bincount(e["district"].ravel().astype(int), minlength=n) * (c.STEP * 111.32) ** 2 * 0.8
        rows = np.flatnonzero(z["unit"] == u)
        rows_by_unit[unit] = rows
        dens[unit] = pop[z["local"][rows]] / np.maximum(area[z["local"][rows]], 1e-9)
    allden = np.concatenate([dens[u][z["has"][rows_by_unit[u]]] for u in ISO_UNITS] + [dens[u][~z["has"][rows_by_unit[u]]] for u in ISO_UNITS])
    p10 = float(np.quantile(allden, 0.10))
    out = []
    for unit in ISO_UNITS:
        u = names.index(unit)
        rows = rows_by_unit[unit]
        target = (~z["has"][rows]) & (dens[unit] < p10)
        district, usable, x, ter, ox, oy = v2.grids(unit.lower())
        t = prep.table_file(prep.UNITS[unit][1])  # cached tables of the unit (with the GSW mask when it exists)
        use = t["use"].astype(bool)
        local_of_row = {int(z["local"][r]): i for i, r in enumerate(rows)}
        tgt_local = {int(z["local"][r]) for r in rows[target]}
        flat = np.flatnonzero(use.ravel())
        dist = district.ravel()[flat]
        lookup = np.zeros(int(z["local"].max()) + 2, dtype=bool)
        lookup[list(tgt_local)] = True
        sel = lookup[dist]
        flat, dist = flat[sel], dist[sel]
        xf = x.ravel()[flat]
        row = flat // district.shape[1]
        cell_km2 = ((c.STEP * 111.32) ** 2 * np.cos(np.radians(oy - (row + 0.5) * c.STEP))).astype("float32")
        lam = rng.gamma(max(int(z["unit_events"][u]), 1), 1.0 / 19.0, DRAWS)
        knots = np.interp(v2.KNOT_Q, (np.arange(v2.B) + 0.5) / v2.B, t["xb"])
        res = {}
        for v in ("nofield", "field"):
            a_all, _, s_all, _ = draws[v]
            ud = np.unique(dist)
            a_d = np.stack([a_all[rows[local_of_row[int(d)]]] for d in ud])  # (nd, draws)
            idx = np.searchsorted(ud, dist)
            med = np.empty(len(dist), dtype="float32")
            for i0 in range(0, len(dist), 200_000):  # chunked: the target districts hold tens of millions of pixels
                sl = slice(i0, i0 + 200_000)
                eta = a_d[idx[sl]] - v2.seg_matrix(xf[sl], knots).astype("float64") @ s_all[u]
                med[sl] = np.median(1 - np.exp(-lam[None, :] / (1 + np.exp(-eta))), axis=1)
            res[v] = med
        new = (res["field"] > THR) & (res["nofield"] <= THR)
        grid = np.zeros(district.shape, dtype=bool)
        grid.ravel()[flat[new]] = True
        lab, k = ndimage.label(grid, structure=np.ones((3, 3)))
        km2 = np.zeros(district.shape, dtype="float32")
        km2.ravel()[flat] = cell_km2
        sizes = ndimage.sum(km2, lab, index=np.arange(1, k + 1)) if k else np.array([])
        out.append(dict(unit=unit, target_districts=int(target.sum()), target_km2=float(cell_km2.sum()), density_p10=p10,
                        above_thr_nofield_km2=float(cell_km2[res["nofield"] > THR].sum()), above_thr_field_km2=float(cell_km2[res["field"] > THR].sum()),
                        new_pixels=int(new.sum()), new_km2=float(cell_km2[new].sum()), patches=int(k), patches_ge_1km2=int((sizes >= MIN_KM2).sum()),
                        largest_patch_km2=float(sizes.max()) if k else 0.0))
        print(out[-1], flush=True)
    df = pd.DataFrame(out)
    df["pass_patch_rule"] = df.patches_ge_1km2 == 0
    df["pass_strict_any_pixel"] = df.new_pixels == 0
    df.to_csv(hf.RES / "part2_test_iii.csv", index=False)
    print(df.to_string(index=False), "\nALGERIA PASS (patch rule):", bool(df.pass_patch_rule.all()))


if __name__ == "__main__":
    main()
