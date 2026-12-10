"""
Absolute annual flood probability at 250 m for LAO, KHM, VNM, THA, one pipeline (9 Dec 2026). Generalises ``absolute_probability.py`` (Laos).

Meaning: the chance, in a given year, that a pixel is under water in a flood the satellite record can see (Global Flood Database v3
footprints, MODIS 250 m, 2000-2018). A lower bound on true flooding: cloud hides floods, MODIS misses small floods and flooded forest,
cloud-free views are biased toward drier pixels. A HAZARD layer only: the satellite flooded share failed as a loss key (test (a), K2).

Build, per country: p(pixel i, year) = 1 - exp(-lambda x m_d x w_i), with
  lambda  events per year (N events over 19 years; gamma draw); events = footprints overlapping the country with at least MIN_PIXELS flooded pixels in it,
  m_d     mean share of district d's observed pixels flooded in an event (events observing at least MIN_COVER of the district), shrunk toward the
          country mean with K0 pseudo-events,
  w_i     terrain index: exp(b z) / district mean, capped at CAP, raised to a power GAMMA fitted to the flooded counts; z = standardised log(1+HAND)
          (Laos mean and SD), b the Laos HAND-only coefficient (the one terrain rule used for all four countries, as in ``four_country_map.py``).
The variant that DROPS NEAR-PERMANENT WATER: pixels the footprints mark as permanent water (JRC) are left out, and so are pixels flooded in at least
half of the at least 4 events that observed them (rice paddy, Tonle Sap and Mekong floodplain), which would otherwise saturate the map. Both are shown grey.
Uncertainty: DRAWS draws resample the events, draw lambda from a gamma and b from its normal error; map = median and 89% interval.
Check: in-sample reliability per country (deciles of min(1, m_d w_i^GAMMA) against the observed flooded share of pixel-events).
Weak spot: Vietnam's delta/coastal districts (terrain AUC about 0.65).

Usage: ``systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/absolute_probability_country.py [ISO ...]``
Output: data/processed/fine_flood/flood_probability_250m_<iso>.npz (gitignored; derived from GFD, Copernicus DEM), results/2026-12-08-fine-flood/
abs-prob-{districts,calibration}-<ISO>.csv, abs-prob-summary.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import rasterio

from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = Path("data/processed/fine_flood")
YEARS = 19
K0, MIN_COVER, CAP, DRAWS, MIN_PIXELS = 3.0, 0.2, 20.0, 60, 10
PERSIST_MIN_OBS, PERSIST_SHARE = 4, 0.5
HAND_MEAN, HAND_SD = 4.327, 1.596  # Laos log(1+HAND) mean and SD (as in four_country_map.py)
SEED = 20261209


def read_event(path, ox, oy, shape):
    """flooded, clear_views, jrc_perm_water on the country grid; None if the footprint misses the grid. ``path`` may be a list of tiles (mosaicked)."""
    if isinstance(path, (list, tuple)):
        parts = [r for r in (read_event(q, ox, oy, shape) for q in path) if r is not None]
        if not parts:
            return None
        out = parts[0]
        for more in parts[1:]:
            out = {k: np.where(np.isfinite(out[k]), out[k], more[k]) for k in out}
        return out
    with rasterio.open(path) as src:
        b = src.bounds
        west, north = ox, oy
        east, south = ox + shape[1] * c.STEP, oy - shape[0] * c.STEP
        if b.right <= west or b.left >= east or b.top <= south or b.bottom >= north:
            return None
        window = Window(int(round((ox - b.left) / c.STEP)), int(round((b.top - oy) / c.STEP)), shape[1], shape[0])
        names = list(src.descriptions)
        out = {}
        for key in ("flooded", "clear_views", "jrc_perm_water"):
            out[key] = src.read(names.index(key) + 1, window=window, boundless=True, fill_value=np.nan).astype(
                "float32"
            )
    return out


def shrunk_mean(observed_d, flooded_d, usable_d, events):
    o, k = observed_d[events], flooded_d[events]
    valid = o >= MIN_COVER * np.maximum(usable_d, 1)[None, :]
    share = np.where(valid, k / np.maximum(o, 1), 0.0)
    n = valid.sum(axis=0)
    country = k[valid].sum() / max(o[valid].sum(), 1)
    return (share.sum(axis=0) + K0 * country) / (n + K0), n, country


def run(iso: str, beta: float, se: float) -> dict:
    rng = np.random.default_rng(SEED)
    idx = np.load(OUT / f"pixel_index_{iso.lower()}.npz")
    district = idx["district"].astype(np.int32)
    ox, oy = idx["origin"]
    shape = district.shape
    usable = np.isfinite(idx["index"]) & (district > 0)
    terrain = np.load(OUT / ("laos_terrain_250m.npz" if iso == "LAO" else f"{iso.lower()}_terrain_250m.npz"))
    zgrid = ((np.log1p(np.clip(np.where(usable, terrain["hand_m"], np.nan), 0, None)) - HAND_MEAN) / HAND_SD).astype(
        "float32"
    )
    n_district = int(district.max())
    usable_d = np.bincount(district[usable], minlength=n_district + 1)
    events = {e["dfo"]: e for e in c.gfd_events()}

    # pass 1: choose events; per pixel events observed / flooded; permanent-water flag
    o_pix = np.zeros(shape, dtype="int16")
    k_pix = np.zeros(shape, dtype="int16")
    perm = np.zeros(shape, dtype=bool)
    kept = []
    for dfo, e in events.items():
        band = read_event(e["path"], ox, oy, shape)
        if band is None:
            continue
        fl = band["flooded"]
        observed = np.isfinite(fl) & (band["clear_views"] > 0) & (band["jrc_perm_water"] != 1) & usable
        perm |= (band["jrc_perm_water"] == 1) & usable
        hit = observed & (fl > 0)
        if hit.sum() < MIN_PIXELS:
            continue
        kept.append(dfo)
        o_pix += observed
        k_pix += hit
    n_events = len(kept)
    persistent = (o_pix >= PERSIST_MIN_OBS) & (k_pix >= PERSIST_SHARE * np.maximum(o_pix, 1)) & usable
    use = usable & ~persistent & ~perm
    print(
        iso,
        n_events,
        "events;",
        int(usable.sum()),
        "usable;",
        int(persistent.sum()),
        "persistent;",
        int((perm & usable).sum()),
        "permanent",
        flush=True,
    )

    # pass 2: district counts without persistent / permanent pixels
    observed_d = np.zeros((n_events, n_district + 1))
    flooded_d = np.zeros((n_events, n_district + 1))
    o_use = np.zeros(shape, dtype="int16")
    k_use = np.zeros(shape, dtype="int16")
    for i, dfo in enumerate(kept):
        band = read_event(events[dfo]["path"], ox, oy, shape)
        fl = band["flooded"]
        observed = np.isfinite(fl) & (band["clear_views"] > 0) & use
        hit = observed & (fl > 0)
        observed_d[i] = np.bincount(district[observed], minlength=n_district + 1)
        flooded_d[i] = np.bincount(district[hit], minlength=n_district + 1)
        o_use += observed
        k_use += hit
    del band, fl, observed, hit, o_pix, k_pix
    use_d = np.bincount(district[use], minlength=n_district + 1)

    flat = np.flatnonzero(use.ravel())
    dist = district.ravel()[flat]
    z = zgrid.ravel()[flat]
    row = flat // shape[1]
    cell_km2 = ((c.STEP * 111.32) ** 2 * np.cos(np.radians(oy - (row + 0.5) * c.STEP))).astype("float32")
    count = np.bincount(dist, minlength=n_district + 1)

    def weights(b, gamma=1.0):
        w = np.exp(b * z)
        mean = np.bincount(dist, weights=w, minlength=n_district + 1) / np.maximum(count, 1)
        return np.minimum(w / mean[dist], CAP) ** gamma

    full = np.arange(n_events)
    m_hat, n_obs, country = shrunk_mean(observed_d, flooded_d, use_d, full)
    o_f, k_f = o_use.ravel()[flat].astype(float), k_use.ravel()[flat].astype(float)
    keep = o_f > 0

    def reliability(q):
        edges = np.quantile(q[keep], np.linspace(0, 1, 11))
        bin_id = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, 9)
        out = []
        for d in range(10):
            s = keep & (bin_id == d)
            out.append(
                dict(
                    decile=d + 1,
                    predicted=float(np.average(q[s], weights=o_f[s])),
                    observed=float(k_f[s].sum() / o_f[s].sum()),
                    pixel_events=int(o_f[s].sum()),
                )
            )
        return pl.DataFrame(out)

    def loglik(gamma):
        q = np.clip(m_hat[dist] * weights(beta, gamma), 1e-9, 0.999)
        return float((k_f[keep] * np.log(q[keep]) + (o_f[keep] - k_f[keep]) * np.log1p(-q[keep])).sum())

    grid = np.round(np.arange(0.3, 1.21, 0.1), 2)
    scores = [loglik(g) for g in grid]
    gamma = float(grid[int(np.argmax(scores))])
    q = np.minimum(1.0, m_hat[dist] * weights(beta, gamma))
    calibration = reliability(q)
    calibration.write_csv(c.RESULTS / f"abs-prob-calibration-{iso}.csv")
    print(iso, "gamma", gamma, flush=True)
    print(calibration, flush=True)

    # draws, processed in pixel chunks so memory stays small
    lam = rng.gamma(n_events, 1.0 / YEARS, DRAWS)
    bs = beta + se * rng.standard_normal(DRAWS)
    m_draws = np.stack(
        [shrunk_mean(observed_d, flooded_d, use_d, rng.integers(0, n_events, n_events))[0] for _ in range(DRAWS)]
    )
    med, lo, hi = (np.empty(len(flat), dtype="float32") for _ in range(3))
    mean_sum = np.zeros((DRAWS, n_district + 1))
    total = np.zeros(DRAWS)
    wcache = [None] * DRAWS
    step = 400_000
    for r in range(DRAWS):  # per-draw district means of w need the whole country once
        w = np.exp(bs[r] * z)
        mean = np.bincount(dist, weights=w, minlength=n_district + 1) / np.maximum(count, 1)
        wcache[r] = mean.astype("float64")
    for a in range(0, len(flat), step):
        sl = slice(a, a + step)
        d_, z_ = dist[sl], z[sl]
        p = np.empty((DRAWS, len(d_)), dtype="float32")
        for r in range(DRAWS):
            w = np.minimum(np.exp(bs[r] * z_) / wcache[r][d_], CAP) ** gamma
            p[r] = 1.0 - np.exp(-lam[r] * m_draws[r][d_] * w)
        lo[sl], med[sl], hi[sl] = np.quantile(p, [0.055, 0.5, 0.945], axis=0)
        for r in range(DRAWS):
            mean_sum[r] += np.bincount(d_, weights=p[r], minlength=n_district + 1)
            total[r] += float((p[r] * cell_km2[sl]).sum())
    mean_draws = mean_sum / np.maximum(count, 1)

    grids = {}
    for name, v in (("p_median", med), ("p_lo89", lo), ("p_hi89", hi)):
        g = np.full(shape, np.nan, dtype="float32")
        g.ravel()[flat] = v
        grids[name] = g
    np.savez_compressed(
        OUT / f"flood_probability_250m_{iso.lower()}.npz",
        origin=np.array([ox, oy]),
        step=c.STEP,
        years=YEARS,
        district=district,
        persistent_or_permanent=((persistent | perm) & usable).astype("uint8"),
        events_observed=n_obs.astype("int16"),
        note="annual probability a pixel is under water in a satellite-visible flood (lower bound), near-permanent water dropped",
        **grids,
    )
    pl.DataFrame(
        dict(
            district=np.arange(1, n_district + 1),
            usable_pixels=usable_d[1:],
            kept_pixels=use_d[1:],
            events_observed=n_obs[1:],
            share_per_event=m_hat[1:],
            annual_mean_p=np.median(mean_draws[:, 1:], axis=0),
            annual_mean_p_lo89=np.quantile(mean_draws[:, 1:], 0.055, axis=0),
            annual_mean_p_hi89=np.quantile(mean_draws[:, 1:], 0.945, axis=0),
        )
    ).write_csv(c.RESULTS / f"abs-prob-districts-{iso}.csv")
    pc = np.quantile(med, [0.5, 0.99])
    return dict(
        iso=iso,
        events=n_events,
        usable_pixels=int(usable.sum()),
        persistent_share=float(persistent.sum() / usable.sum()),
        permanent_share=float((perm & usable).sum() / usable.sum()),
        gamma=gamma,
        events_per_year=n_events / YEARS,
        flooded_km2_median=float(np.median(total)),
        flooded_km2_lo89=float(np.quantile(total, 0.055)),
        flooded_km2_hi89=float(np.quantile(total, 0.945)),
        p_median=float(pc[0]),
        p_p99=float(pc[1]),
        p_max=float(med.max()),
        districts_no_event=int((n_obs[1:] == 0).sum()),
        calib_top_decile_pred=float(calibration["predicted"][9]),
        calib_top_decile_obs=float(calibration["observed"][9]),
    )


def main() -> None:
    isos = sys.argv[1:] or ["LAO", "KHM", "VNM", "THA"]
    coef = pl.read_csv(c.RESULTS / "fine-flood-coefficients-2026-12-08.csv").filter(pl.col("model") == "hand_only")
    beta, se = float(coef["coef"][0]), float(coef["se"][0])
    rows = []
    for iso in isos:
        rows.append(run(iso, beta, se))
        print(rows[-1], flush=True)
        pl.DataFrame(rows).write_csv(c.RESULTS / f"abs-prob-summary-{'-'.join(isos) if len(isos) < 4 else 'all'}.csv")


if __name__ == "__main__":
    main()
