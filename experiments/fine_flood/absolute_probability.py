"""
Absolute flood probability map "A" for Laos on the 250 m grid (follow-up to the relative index; scope note 2026-12-08d).

Meaning: the chance, in a given year, that a pixel is under water in a flood the satellite record can see (Global Flood
Database v3 footprints, MODIS 250 m, the 26 Laos events of 2000-2018). It is a lower bound on true flooding: cloud hides
floods, MODIS misses small floods and flooded forest, and cloud-free views are biased toward drier pixels.

Build: p(pixel i, year) = 1 - exp(-lambda x m_d x w_i), where
  lambda  the number of Laos events per year (N events over YEARS years, a gamma draw),
  m_d     the mean share of district d's observed pixels that was flooded in an event, shrunk toward the country mean with
          K0 pseudo-events (an event counts for district d when at least MIN_COVER of its pixels were observed),
  w_i     the relative index of ``relative_index.py`` raised to a power GAMMA fitted to the footprints' flooded counts
          (exp of the HAND and river-distance terms, divided by the district mean, capped at CAP), so that the district's mean pixel carries m_d.
Uncertainty: DRAWS draws that resample the events with replacement (m_d), draw lambda from a gamma and draw the two terrain
slopes from their district-clustered normal errors (independent); the power GAMMA is held at its fitted value. The map shows the median of the draws and an 89% interval.

Check: in-sample reliability of the per-event flooded probability min(1, m_d w_i) against the observed flooded share of
pixel-events, in deciles of the prediction.

Usage: ``pixi run python -I experiments/fine_flood/absolute_probability.py``
Output: data/processed/fine_flood/laos_flood_probability_250m.npz (gitignored; derived from Global Flood Database, Copernicus
DEM, HydroRIVERS) and results/2026-12-08-fine-flood/absolute-probability-{districts,calibration}-2026-12-08.csv and -map-2026-12-08.png
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as m

c = m.c
YEARS = 19  # 2000-2018, the Global Flood Database's span
K0 = 3.0
MIN_COVER = 0.2
CAP = 20.0
DRAWS = 60
SEED = 20261209
NAMES = ["hand", "river"]


def event_counts(dfo_kept, district, usable, n_district):
    """Per event and district: observed and flooded pixels; and per pixel: events observed and events flooded."""
    events = {e["dfo"]: e for e in c.gfd_events()}
    n_events = len(dfo_kept)
    observed_d = np.zeros((n_events, n_district + 1))
    flooded_d = np.zeros((n_events, n_district + 1))
    o_pix = np.zeros(district.shape, dtype="int16")
    k_pix = np.zeros(district.shape, dtype="int16")
    for i, dfo in enumerate(dfo_kept):
        cut = c.read_laos(events[int(dfo)]["path"])
        band = cut["bands"]
        flooded = band["flooded"]
        observed = np.isfinite(flooded) & (band["clear_views"] > 0) & (band["jrc_perm_water"] != 1) & usable
        hit = observed & (flooded > 0)
        observed_d[i] = np.bincount(district[observed], minlength=n_district + 1)
        flooded_d[i] = np.bincount(district[hit], minlength=n_district + 1)
        o_pix += observed.astype("int16")
        k_pix += hit.astype("int16")
    return observed_d, flooded_d, o_pix, k_pix


def shrunk_mean(observed_d, flooded_d, usable_d, events, k0):
    """District mean flooded share per event, shrunk toward the country mean with k0 pseudo-events."""
    o, k = observed_d[events], flooded_d[events]
    valid = o >= MIN_COVER * np.maximum(usable_d, 1)[None, :]
    share = np.where(valid, k / np.maximum(o, 1), 0.0)
    n = valid.sum(axis=0)
    country = k[valid].sum() / max(o[valid].sum(), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (share.sum(axis=0) + k0 * country) / (n + k0), n, country


def main() -> None:
    rng = np.random.default_rng(SEED)
    px, tab, raw, stats = m.load()
    district_grid, usable = px["district"].astype(int), px["usable"]
    n_district = int(district_grid.max())
    dfo_kept = np.load(m.OUT / "pixel_events.npz")["dfo"]
    usable_d = np.bincount(district_grid[usable], minlength=n_district + 1)
    observed_d, flooded_d, o_pix, k_pix = event_counts(dfo_kept, district_grid, usable, n_district)
    n_events = len(dfo_kept)
    print(n_events, "events;", int(usable.sum()), "usable pixels", flush=True)

    coef = pl.read_csv(c.RESULTS / "relative-index-coefficients-2026-12-08.csv")
    b = np.array([coef.filter(pl.col("term") == k)["coef"][0] for k in NAMES])
    se = np.array([coef.filter(pl.col("term") == k)["se"][0] for k in NAMES])

    flat = np.flatnonzero(usable.ravel())
    dist = district_grid.ravel()[flat]
    z = [((raw[k] - stats[k][0]) / stats[k][1]).ravel()[flat].astype("float32") for k in NAMES]
    cell_km2 = (c.STEP * 111.32) ** 2 * np.cos(np.radians(22.5 - (flat // usable.shape[1]) * c.STEP))

    def weights(beta, gamma=1.0):
        w = np.exp(gamma * (beta[0] * z[0] + beta[1] * z[1]))
        mean = np.bincount(dist, weights=w, minlength=n_district + 1) / np.maximum(
            np.bincount(dist, minlength=n_district + 1), 1
        )
        return np.minimum(w / mean[dist], CAP)

    # point estimates on the full set of events, for the district table and the reliability check
    full = np.arange(n_events)
    sens = {k0: shrunk_mean(observed_d, flooded_d, usable_d, full, k0) for k0 in (0.0, 1.0, K0, 6.0)}
    m_hat, n_obs, country = sens[K0]
    lam = n_events / YEARS
    o_f, k_f = o_pix.ravel()[flat].astype(float), k_pix.ravel()[flat].astype(float)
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

    # the index is the odds-type weight; a power GAMMA flattens it if the check shows it too steep. GAMMA maximises the
    # binomial likelihood of the pixel-event flooded counts given min(1, m_d w_i^GAMMA / district mean)
    def loglik(gamma):
        qg = np.clip(m_hat[dist] * weights(b, gamma), 1e-9, 0.999)
        return float((k_f[keep] * np.log(qg[keep]) + (o_f[keep] - k_f[keep]) * np.log1p(-qg[keep])).sum())

    grid = np.round(np.arange(0.3, 1.21, 0.05), 2)
    scores = [loglik(g) for g in grid]
    gamma = float(grid[int(np.argmax(scores))])
    reliability(np.minimum(1.0, m_hat[dist] * weights(b, 1.0))).write_csv(
        c.RESULTS / "absolute-probability-calibration-gamma1-2026-12-08.csv"
    )
    print("gamma", gamma, dict(zip(grid.tolist(), np.round(np.array(scores) - max(scores), 1).tolist())), flush=True)
    q = np.minimum(1.0, m_hat[dist] * weights(b, gamma))
    calibration = reliability(q)
    calibration.write_csv(c.RESULTS / "absolute-probability-calibration-2026-12-08.csv")
    print(calibration, flush=True)

    # draws
    p_draws = np.empty((DRAWS, len(flat)), dtype="float32")
    mean_draws = np.empty((DRAWS, n_district + 1))
    total_draws = np.empty(DRAWS)
    for r in range(DRAWS):
        events = rng.integers(0, n_events, n_events)
        m_d, _, _ = shrunk_mean(observed_d, flooded_d, usable_d, events, K0)
        lam_r = rng.gamma(n_events, 1.0 / YEARS)
        w = weights(b + se * rng.standard_normal(2), gamma)
        p = 1.0 - np.exp(-lam_r * m_d[dist] * w)
        p_draws[r] = p
        mean_draws[r] = np.bincount(dist, weights=p, minlength=n_district + 1) / np.maximum(
            np.bincount(dist, minlength=n_district + 1), 1
        )
        total_draws[r] = float((p * cell_km2).sum())
    lo, med, hi = (np.empty(len(flat), dtype="float32") for _ in range(3))
    for a in range(0, len(flat), 500_000):
        chunk = np.quantile(p_draws[:, a : a + 500_000], [0.055, 0.5, 0.945], axis=0)
        lo[a : a + 500_000], med[a : a + 500_000], hi[a : a + 500_000] = chunk
    grids = {}
    for name, v in (("p_median", med), ("p_lo89", lo), ("p_hi89", hi)):
        g = np.full(usable.shape, np.nan, dtype="float32")
        g.ravel()[flat] = v
        grids[name] = g
    np.savez_compressed(
        m.OUT / "laos_flood_probability_250m.npz",
        origin=np.array(c.ORIGIN),
        step=c.STEP,
        years=YEARS,
        note="annual probability a pixel is under water in a satellite-visible flood (lower bound)",
        **grids,
    )

    table = pl.DataFrame(
        dict(
            district=np.arange(1, n_district + 1),
            usable_pixels=usable_d[1:],
            events_observed=n_obs[1:],
            share_per_event_raw=sens[0.0][0][1:],
            share_per_event_k1=sens[1.0][0][1:],
            share_per_event_k3=m_hat[1:],
            share_per_event_k6=sens[6.0][0][1:],
            annual_mean_p=np.median(mean_draws[:, 1:], axis=0),
            annual_mean_p_lo89=np.quantile(mean_draws[:, 1:], 0.055, axis=0),
            annual_mean_p_hi89=np.quantile(mean_draws[:, 1:], 0.945, axis=0),
        )
    )
    table.write_csv(c.RESULTS / "absolute-probability-districts-2026-12-08.csv")
    print("events per year", lam, "country mean flooded share per event", country)
    print(
        "expected flooded area, km2 per year (median, 89%):",
        np.median(total_draws),
        np.quantile(total_draws, [0.055, 0.945]),
    )
    print(
        "annual probability, usable pixels: median of medians",
        float(np.median(med)),
        "p99",
        float(np.quantile(med, 0.99)),
        "max",
        float(med.max()),
    )
    print(
        "district mean annual p: min / median / max",
        table["annual_mean_p"].min(),
        table["annual_mean_p"].median(),
        table["annual_mean_p"].max(),
        flush=True,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.colors import LogNorm

    ny, nx = usable.shape
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_under("#e8e8e8")
    fig, ax = plt.subplots(figsize=(6.4, 9))
    img = ax.imshow(
        grids["p_median"],
        cmap=cmap,
        norm=LogNorm(vmin=1e-3, vmax=0.2),
        extent=(c.ORIGIN[0], c.ORIGIN[0] + nx * c.STEP, c.ORIGIN[1] - ny * c.STEP, c.ORIGIN[1]),
    )
    nodata = np.where(usable & (n_obs[district_grid] == 0), 1.0, np.nan)  # districts no usable footprint reached
    ax.imshow(
        nodata,
        cmap="Greys",
        vmin=0,
        vmax=3,
        alpha=0.35,
        extent=(c.ORIGIN[0], c.ORIGIN[0] + nx * c.STEP, c.ORIGIN[1] - ny * c.STEP, c.ORIGIN[1]),
    )
    cb = fig.colorbar(img, ax=ax, shrink=0.6, extend="both")
    cb.set_label("chance per year of being under water in a satellite-visible flood")
    cb.set_ticks([1e-3, 1e-2, 1e-1])
    cb.set_ticklabels(["0.1%", "1%", "10%"])
    ax.set_xlim(100, 107.7)
    ax.set_ylim(13.9, 22.5)
    ax.set_title(
        "Laos: annual flood probability at 250 m (lower bound)\nGlobal Flood Database 2000-2018 x terrain index\ngrey-shaded districts: no footprint reached them, level = country average",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(c.RESULTS / "absolute-probability-map-2026-12-08.png", dpi=130)


if __name__ == "__main__":
    main()
