"""
Flash-flood pilot (10 Dec 2026): repeat fits, held-out event score, placebo and stability for one country. Checks as pre-registered in
results/2026-12-08-fine-flood/summary-flash-flood-pilot-2026-12-10.md (a: held-out log score, b: placebo, d: stability).

Model family: the Morocco launcher's areal-Poisson SVGP (``geo_hazard_build.fit_areal_gp``) with two-stage start (variational parameters first), intercept
started at log(events / population) and up to 3 restarts. Variants: H (HydroRIVERS river + coast), S10/S25/S100 (small-stream distance at that upstream area + coast),
SH (river + S25 + coast; S25 is the middle threshold, fixed before looking), and for MAR the MERIT versions M10/M25/M100.
Target: EM-DAT Flood events (all subtypes) with at least one named GADM unit; each event's window is the union of its named units (people-weighted).
Held-out score of an event = log( mean fitted rate over its window / mean fitted rate over the country ), people-weighted (0 = no better than population alone).
Usage: ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/pilot_fit.py MAR cv``  (stage: cv | stab | placebo)
"""

import sys
import time

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import scipy.optimize

sys.path.insert(0, "/home/jan/work/scratch")
import geo_hazard_build as b

from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from climate_risk import load_shapefile
from climate_risk.data_functions.emdat_processing import load_emdat_events
from climate_risk.geo.raster import build_cell_grid, dissolve_place_boundary
from climate_risk.models.aggregation import Aggregation

OUT = Path("data/processed/fine_flood")
RES = Path("results/2026-12-08-fine-flood/pilot")
FOLDS, SEED, N_BOOT = 5, 20261210, 2000
MIN_POP_CELL = 100.0
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def load_country(iso: str):
    base = np.load(OUT / f"pilot_baseline_{iso.lower()}.npz")
    st = np.load(OUT / f"pilot_features_{iso.lower()}.npz")
    cols = {"river": base["log_river"], "coast": base["log_coast"]}
    for t in (10, 25, 100):
        cols[f"s{t}"] = st[f"log_dist_s{t}"]
        if f"merit_log_dist_s{t}" in st.files:
            cols[f"m{t}"] = st[f"merit_log_dist_s{t}"]
    n_fill = {}
    for k, v in cols.items():
        bad = ~np.isfinite(v)
        n_fill[k] = int(bad.sum())
        cols[k] = np.where(
            bad, np.nanmedian(v), v
        )  # cells outside the terrain blocks (islands) take the country median, counted
    return base["lon"], base["lat"], base["population"], cols, n_fill


VARIANTS = {
    "H": ["river", "coast"],
    "S10": ["s10", "coast"],
    "S25": ["s25", "coast"],
    "S100": ["s100", "coast"],
    "SH": ["river", "s25", "coast"],
    "M10": ["m10", "coast"],
    "M25": ["m25", "coast"],
    "M100": ["m100", "coast"],
}


def build_events(iso: str, grid, pop):
    ev = (
        load_emdat_events(b.CACHE)
        .filter((pl.col("Disaster Type") == "Flood") & (pl.col("ISO") == iso))
        .select("DisNo.", "Disaster Subtype")
    )
    geography, windows, _ = b.build_event_windows(iso, climate_related_only=False)
    windows = windows.join(ev, on="DisNo.", how="inner").filter(pl.col("n_units") > 0)
    geography = geography.filter(pl.col("DisNo.").is_in(windows["DisNo."]))
    agg, region = b.build_aggregations(iso, grid, geography, windows, pop)
    meta = (
        windows.select("DisNo.", "year", "finest_level", "Disaster Subtype")
        .to_pandas()
        .set_index("DisNo.")
        .reindex(list(agg.units))
        .reset_index()
    )
    return agg, region, meta


def subset(agg: Aggregation, idx: np.ndarray) -> Aggregation:
    coo = agg.matrix[idx].tocoo()
    return Aggregation(
        units=tuple(agg.units[i] for i in idx), rows=coo.row, columns=coo.col, weights=coo.data, n_cells=agg.n_cells
    )


def fit(iso, grid, pop, feats: np.ndarray, agg: Aggregation, region, *, perturb_seed: int | None = None) -> np.ndarray:
    """Fit and return the per-cell fitted rate. Same two-stage start and restarts as the Morocco launcher."""
    mean, sd = feats.mean(0), feats.std(0)
    z = (feats - mean) / np.where(sd > 0, sd, 1.0)
    original = scipy.optimize.minimize
    n = z.shape[1]

    def two_stage(fun, x0, **kw):
        x0 = np.array(x0, dtype=float)
        x0[n] = np.log(agg.n_units / pop.sum())
        if perturb_seed is not None:
            x0[: n + 1] += np.random.default_rng(perturb_seed).normal(0, 0.1, n + 1)
        free = np.arange(n + 2, len(x0))
        fixed = x0.copy()

        def stage1(u, *a):
            x = fixed.copy()
            x[free] = u
            v, g = fun(x, *a)
            return v, g[free]

        r1 = original(stage1, x0[free], **{**kw, "options": {**kw.get("options", {}), "maxiter": 400}})
        x0 = fixed.copy()
        x0[free] = r1.x
        r = original(fun, x0, **kw)
        for _ in range(3):
            prev = r.fun
            r = original(fun, r.x, **kw)
            if prev - r.fun <= 1e-4 * abs(r.fun):
                break
        return r

    scipy.optimize.minimize = two_stage
    try:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            _, rate = b.fit_areal_gp(iso, grid, z, agg, region, n_features=n)
    finally:
        scipy.optimize.minimize = original
    return rate


def event_scores(agg: Aggregation, idx: np.ndarray, rate: np.ndarray, pop: np.ndarray) -> np.ndarray:
    M = agg.matrix[idx]
    w = np.asarray(M.sum(1)).ravel()
    num = np.asarray(M @ rate).ravel() / np.maximum(w, 1e-12)
    return np.log(num / (np.sum(pop * rate) / pop.sum()))


def relocate(agg: Aggregation, lon, lat, pop, rng) -> Aggregation:
    """Placebo: move each event's window to a random place, keeping its number of cells (nearest cells around a random populated centre)."""
    tree = cKDTree(np.column_stack([lon, lat]))
    populated = np.flatnonzero(pop >= MIN_POP_CELL)
    M = agg.matrix.tocsr()
    rows, cols, wts = [], [], []
    for e in range(agg.n_units):
        k = M.indptr[e + 1] - M.indptr[e]
        centre = rng.choice(populated)
        _, near = tree.query([lon[centre], lat[centre]], k=int(min(max(k, 1), len(lon))))
        near = np.atleast_1d(near)
        rows += [e] * len(near)
        cols += near.tolist()
        wts += pop[near].tolist()
    return Aggregation(
        units=agg.units, rows=np.array(rows), columns=np.array(cols), weights=np.array(wts), n_cells=agg.n_cells
    )


def boot_ci(d: np.ndarray, rng) -> tuple[float, float, float]:
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
    return float(d.mean()), float(np.quantile(m, 0.055)), float(np.quantile(m, 0.945))


def main(iso: str, stage: str, only: list[str] | None = None) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    world = load_shapefile("world", b.CACHE)
    grid = build_cell_grid(
        dissolve_place_boundary(world[world["ISO_A3"] == iso], iso3=iso), resolution_km=b.RESOLUTION_KM
    )
    lon, lat, pop, cols, n_fill = load_country(iso)
    assert len(lon) == len(grid.cells)
    agg, region, meta = build_events(iso, grid, pop)
    log(
        f"{iso}: {agg.n_units} located flood events; cells filled with median: {n_fill}; flash {int((meta['Disaster Subtype'] == 'Flash flood').sum())}; finest level counts {meta['finest_level'].value_counts().sort_index().to_dict()}"
    )
    meta.to_csv(RES / f"events_{iso}.csv", index=False)
    variants = [v for v in VARIANTS if all(c in cols for c in VARIANTS[v])]
    if only:
        variants = [v for v in variants if v in only]
    X = {v: np.column_stack([cols[c] for c in VARIANTS[v]]) for v in variants}
    rng = np.random.default_rng(SEED)
    folds = rng.permutation(agg.n_units) % FOLDS
    if stage == "cv":
        rows = []
        for v in variants:
            sc = np.full(agg.n_units, np.nan)
            for f in range(FOLDS):
                tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
                rate = fit(iso, grid, pop, X[v], subset(agg, tr), region)
                sc[te] = event_scores(agg, te, rate, pop)
            log(f"{iso} {v}: held-out mean score {np.nanmean(sc):.3f}")
            pd.DataFrame(dict(DisNo=list(agg.units), variant=v, fold=folds, score=sc)).to_csv(
                RES / f"cv_{iso}_{v}.csv", index=False
            )
    elif stage == "stab":
        out = []
        for v in variants:
            maps = []
            for s in range(5):
                r = np.random.default_rng(SEED + s)
                keep = np.sort(r.choice(agg.n_units, size=max(int(0.8 * agg.n_units), 3), replace=False))
                maps.append(fit(iso, grid, pop, X[v], subset(agg, keep), region, perturb_seed=SEED + s))
            sel = pop >= MIN_POP_CELL
            rho = [spearmanr(maps[i][sel], maps[j][sel])[0] for i in range(5) for j in range(i + 1, 5)]
            log(f"{iso} {v}: pairwise Spearman min {np.min(rho):.3f} median {np.median(rho):.3f}")
            out.append(
                dict(
                    iso=iso,
                    variant=v,
                    min_spearman=float(np.min(rho)),
                    median_spearman=float(np.median(rho)),
                    n_cells=int(sel.sum()),
                )
            )
            np.save(RES / f"map_{iso}_{v}.npy", np.mean(maps, axis=0))
            pd.DataFrame(out[-1:]).to_csv(RES / f"stab_{iso}_{v}.csv", index=False)
    elif stage == "placebo":
        cv = pd.concat([pd.read_csv(f) for f in sorted(RES.glob(f"cv_{iso}_*.csv"))])
        small = [v for v in ("S10", "S25", "S100") if v in variants]
        best = cv[cv.variant.isin(small)].groupby("variant").score.mean().idxmax()
        n_pl = int(sys.argv[3]) if len(sys.argv) > 3 else 20
        part = RES / f"placebo_{iso}_partial.csv"  # one row per finished relocation, so a reboot costs only the one running
        gains = pd.read_csv(part).gain.tolist() if part.exists() else []
        for k in range(len(gains), n_pl):
            r = np.random.default_rng(SEED + 1000 + k)
            pl_agg = relocate(agg, lon, lat, pop, r)
            res = {}
            for v in ("H", best):
                sc = np.full(agg.n_units, np.nan)
                for f in range(FOLDS):
                    tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
                    rate = fit(iso, grid, pop, X[v], subset(pl_agg, tr), region)
                    sc[te] = event_scores(pl_agg, te, rate, pop)
                res[v] = np.nanmean(sc)
            gains.append(res[best] - res["H"])
            log(f"{iso} placebo {k}: gain {gains[-1]:.3f}")
            pd.DataFrame(dict(placebo=range(len(gains)), best=best, gain=gains)).to_csv(part, index=False)
        pd.DataFrame(dict(placebo=range(n_pl), best=best, gain=gains)).to_csv(RES / f"placebo_{iso}.csv", index=False)


def stage_has_variants(stage: str) -> bool:
    return stage in ("cv", "stab")


if __name__ == "__main__":
    main(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3].split(",") if len(sys.argv) > 3 and stage_has_variants(sys.argv[2]) else None,
    )
