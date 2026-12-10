"""
Emergence test A (task 9 Dec b, part 2): does flood extent climb the terrain in bigger events? Laos, MODIS 250 m and
Sentinel-1 90 m pixel tables.

Model, as in ``model.py`` / ``s1_model.py``: logit P(flooded) = event (or day) intercept + district intercept + slopes on
log(1 + HAND), log river distance, terrain slope, plus
    size              the event's size in the pixel's district (main effect), and
    hand x size       the test term: positive = the HAND slope is less steep in bigger events.
Event size (primary) = the district's rx5day z-score for the event's dates: the largest 5-day rain total (CHIRPS daily,
district mean) ending between the event's start and end dates, minus the district's mean annual rx5day (1990-2023), divided
by the district's SD. Sentinel-1 days within one episode (gap under 10 days) share the episode's window.
Alternative size (MODIS only): the district's flooded share of observed pixels in the event (partly circular).

Pass rules, fixed in advance:
  (i)   interaction positive and its 89% interval (district-clustered) excludes 0 on the rx5day measure;
  (ii)  held-out within-district AUC improves by at least 0.01 over the same model without the interaction, for the event
        (episode) split and the block split (the baseline keeps the size main effect, so the gain is the interaction's);
  (iii) with event sizes shuffled across events, the interaction interval includes 0.
Check: correlation between event size and the share of the district observed (MODIS: from the rasters, per event and
district; Sentinel-1: Laos-wide observed share per day), and the interaction refitted with observed share and hand x
observed share as controls.

Usage: ``pixi run python experiments/fine_flood/emergence_a.py modis|s1 [--resume]`` (``--resume`` continues the held-out AUC splits
from the saved CSV). Memory: Sentinel-1 rows are a 2 million row uniform sample, float32 arrays and smaller fit samples; wrap in
``systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0`` so only this job dies if it ever grows too large.
Output: results/2026-12-08-fine-flood/emergence-a-{modis,s1}-{coefficients,auc,checks}.csv
"""

import sys
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
import xarray as xr

from exactextract import exact_extract
from exactextract.raster import NumPyRasterSource
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import model as modis
import s1_model as s1

OUT = Path("data/processed/fine_flood")
RES = Path("results/2026-12-08-fine-flood")
RAIN = Path("data/raw/covariates/LAO/chirps")
SEED = 20261209
Z89 = 1.598
MIN_DISTRICT_ROWS = 200
MIN_AUC_ROWS = 50
N_SPLITS, N_PLACEBO = 10, 10
MAIN_ROWS, FIT_ROWS, TEST_ROWS = 300_000, 120_000, 300_000  # MODIS (run 9 Dec)
S1_MAIN_ROWS, S1_FIT_ROWS, S1_TEST_ROWS = (
    200_000,
    100_000,
    200_000,
)  # smaller: memory (the first Sentinel-1 run was killed by the out-of-memory killer)
S1_SAMPLE_ROWS = 2_000_000  # uniform sample of the 9.2 million observed rows, taken before any array is built
Z_FIRST, Z_LAST = 1990, 2023


def district_rain() -> tuple[np.ndarray, np.ndarray]:
    """Daily district-mean CHIRPS rain (mm) for the 142 ADM2 districts, 1990 to the last file; cached."""
    cache = OUT / "laos_district_rain_daily.npz"
    if cache.exists():
        z = np.load(cache)
        return z["dates"], z["rain"]
    adm2 = c.laos_units(2)
    files = [f for f in sorted(RAIN.glob("chirps_v2_daily_*.nc")) if int(f.stem[-4:]) >= Z_FIRST]
    first = xr.open_dataset(files[0])
    lat, lon = first.lat.values.astype(float), first.lon.values.astype(float)
    ny, nx = len(lat), len(lon)
    dy, dx = abs(np.diff(lat).mean()), abs(np.diff(lon).mean())
    source = NumPyRasterSource(
        np.ones((ny, nx)),
        xmin=lon[0] - dx / 2,
        ymin=lat[0] - dy / 2,
        xmax=lon[-1] + dx / 2,
        ymax=lat[-1] + dy / 2,
        nodata=-1.0,
    )
    weights = np.zeros((len(adm2), ny * nx))
    cover = exact_extract(source, adm2[["geometry"]], ["cell_id", "coverage"], output="pandas")
    for number, (_, row) in enumerate(cover.iterrows()):
        weights[number, np.asarray(row["cell_id"]).astype(int)] = np.asarray(row["coverage"])
    weights /= weights.sum(axis=1, keepdims=True)
    dates, series = [], []
    for path in files:
        ds = xr.open_dataset(path)
        arr = np.nan_to_num(ds.precip.values[:, ::-1, :].reshape(ds.sizes["time"], -1), nan=0.0)
        series.append(arr @ weights.T)
        dates.append(ds.time.values.astype("datetime64[D]"))
    dates, rain = np.concatenate(dates), np.concatenate(series, axis=0).T.astype("float32")
    np.savez_compressed(cache, dates=dates, rain=rain)
    return dates, rain


class Rain:
    """Largest 5-day rain per district in a date window as a z-score against the district's annual rx5day."""

    def __init__(self) -> None:
        self.dates, rain = district_rain()
        cs = np.cumsum(rain.astype("float64"), axis=1)
        self.r5 = np.full_like(cs, np.nan)
        self.r5[:, 4:] = cs[:, 4:] - np.concatenate([np.zeros((cs.shape[0], 1)), cs[:, :-5]], axis=1)
        years = self.dates.astype("datetime64[Y]").astype(int) + 1970
        annual = np.stack([np.nanmax(self.r5[:, years == y], axis=1) for y in range(Z_FIRST, Z_LAST + 1)], axis=1)
        self.mean, self.sd = annual.mean(axis=1), annual.std(axis=1)

    def z(self, start, end) -> np.ndarray:
        window = (self.dates >= np.datetime64(start)) & (self.dates <= np.datetime64(end))
        return (np.nanmax(self.r5[:, window], axis=1) - self.mean) / self.sd


def modis_rows(rain: Rain) -> dict:
    px, tab, raw, stats = modis.load()
    event_dates = {e["dfo"]: (e["start"], e["end"]) for e in c.gfd_events()}
    n_events = len(tab["dfo"])
    z = np.stack([rain.z(*event_dates[int(d)]) for d in tab["dfo"]])  # (events, districts)
    pixel = tab["pixel"]
    district = px["district"].ravel()[pixel].astype(int) - 1
    unit = tab["event"].astype(int)
    rows = {
        "y": tab["y"].astype(int),
        "unit": unit,
        "inter": unit,
        "district": district,
        "hand": (raw["hand"].ravel()[pixel] - stats["hand"][0]) / stats["hand"][1],
        "river": (raw["river"].ravel()[pixel] - stats["river"][0]) / stats["river"][1],
        "slope": (raw["slope"].ravel()[pixel] - stats["slope"][0]) / stats["slope"][1],
        "size_matrix": z,
    }
    # block id as in model.py
    ny, nx = px["district"].shape
    yy, xx = pixel // nx, pixel % nx
    rows["block"] = (
        np.floor((yy * modis.STEP_DEG if hasattr(modis, "STEP_DEG") else yy * 0.002245788) / 0.5) * 1000
        + np.floor((xx * 0.002245788) / 0.5)
    ).astype(int)
    rows["obs_cache"] = observed_modis(tab, px)
    return rows


def observed_modis(tab, px) -> dict:
    """Observed share and flooded share of observed pixels per (event, district), from the footprint rasters; cached."""
    cache = OUT / "emergence_modis_observed.npz"
    if cache.exists():
        z = np.load(cache)
        return {"obs": z["obs"], "flooded": z["flooded"]}
    events = {e["dfo"]: e["path"] for e in c.gfd_events()}
    district, usable = px["district"].astype(int) - 1, px["usable"]
    n_d = 142
    total = np.bincount(district[usable], minlength=n_d).astype(float)
    obs, flooded = np.zeros((len(tab["dfo"]), n_d)), np.zeros((len(tab["dfo"]), n_d))
    for i, dfo in enumerate(tab["dfo"]):
        cut = c.read_laos(events[int(dfo)])
        f = cut["bands"]["flooded"]
        seen = np.isfinite(f) & (cut["bands"]["clear_views"] > 0) & (cut["bands"]["jrc_perm_water"] != 1) & usable
        obs[i] = np.bincount(district[seen], minlength=n_d) / np.maximum(total, 1)
        flooded[i] = np.bincount(district[seen & (f > 0)], minlength=n_d) / np.maximum(
            np.bincount(district[seen], minlength=n_d), 1
        )
        print("observed share", i, flush=True)
    np.savez_compressed(cache, obs=obs, flooded=flooded)
    return {"obs": obs, "flooded": flooded}


def s1_rows(rain: Rain) -> dict:
    """Sentinel-1 rows from a uniform sample of the observed cells; only the needed columns are read."""
    columns = ["day", "cell", "kind", "hand", "slope", "district", "river_m"]
    t = pl.scan_parquet(OUT / "s1_pixel_table_90m.parquet").filter(pl.col("kind") < 2).select(columns).collect()
    if len(t) > S1_SAMPLE_ROWS:
        t = t.sample(n=S1_SAMPLE_ROWS, seed=SEED)
    cell = t["cell"].to_numpy()
    lat = s1.Y0 - (cell // s1.GW + 0.5) * s1.COARSE
    lon = s1.X0 + (cell % s1.GW + 0.5) * s1.COARSE
    terrain = np.load(OUT / "laos_terrain_250m.npz")["hand_m"]
    r250 = np.clip(np.floor((s1.ORIGIN250[1] - lat) / s1.STEP250).astype(int), 0, terrain.shape[0] - 1)
    c250 = np.clip(np.floor((lon - s1.ORIGIN250[0]) / s1.STEP250).astype(int), 0, terrain.shape[1] - 1)
    keep = np.isfinite(terrain[r250, c250])  # as in s1_model.py: rows where the 250 m HAND exists
    t = t.filter(pl.Series(keep)).with_columns(pl.Series("lat", lat[keep]), pl.Series("lon", lon[keep]))
    del terrain, cell, lat, lon
    day = t["day"].to_numpy().astype(int)
    day_to_ep = s1.episodes(np.unique(day))
    ordered = np.array(sorted(day_to_ep))
    episode_of_day = np.array([day_to_ep[d] for d in ordered])
    n_ep = int(episode_of_day.max()) + 1
    windows = {}
    for d, e in day_to_ep.items():
        date = np.datetime64(f"{str(d)[:4]}-{str(d)[4:6]}-{str(d)[6:]}")
        lo, hi = windows.get(e, (date, date))
        windows[e] = (min(lo, date), max(hi, date))
    z = np.stack([rain.z(*windows[e]) for e in range(n_ep)])
    episode = episode_of_day[np.searchsorted(ordered, day)]
    hand = np.log1p(np.clip(t["hand"].to_numpy().astype("float64"), 0, None))
    river = np.log(t["river_m"].to_numpy().astype("float64") + 45.0)
    slope = t["slope"].to_numpy().astype("float64")
    standard = lambda v: ((v - v.mean()) / v.std()).astype("float32")  # noqa: E731
    summary = pd.read_csv(RES / "s1_day_summary.csv").set_index("day")
    obs_day = (summary["observed"] / summary["cells"]).to_dict()
    lat, lon = t["lat"].to_numpy(), t["lon"].to_numpy()
    return {
        "y": t["kind"].to_numpy().astype(int),
        "unit": episode,
        "inter": day,
        "district": t["district"].to_numpy().astype(int) - 1,
        "hand": standard(hand),
        "river": standard(river),
        "slope": standard(slope),
        "size_matrix": z,
        "block": (np.floor((s1.Y0 - lat) / 0.5) * 1000 + np.floor((lon - s1.X0) / 0.5)).astype("int32"),
        "obs_day": np.array([obs_day[int(d)] for d in day]),
        "day_obs_by_episode": np.array(
            [np.mean([obs_day[d] for d, e in day_to_ep.items() if e == k]) for k in range(n_ep)]
        ),
    }


def design(
    rows: dict,
    idx: np.ndarray,
    groups: list,
    units: np.ndarray,
    size: np.ndarray,
    extra: np.ndarray | None,
    interaction: bool,
) -> np.ndarray:
    hand = rows["hand"][idx]
    cols = [hand, rows["river"][idx], rows["slope"][idx], size]
    if interaction:
        cols.append(hand * size)
    if extra is not None:
        cols += ([extra] if rows["extra_main"] else []) + [hand * extra]
    x = np.column_stack(cols)
    inter = (rows["inter"][idx][:, None] == units[None, :]).astype("float32")
    group = (rows["group"][idx][:, None] == np.array(groups[1:])[None, :]).astype("float32")
    return x, np.hstack([inter, group, x.astype("float32")])


def fit(rows, idx, groups, units, size, extra, interaction, cluster=False):
    y = rows["y"][idx]
    x, full = design(rows, idx, groups, units, size, extra, interaction)
    k = x.shape[1]
    keep_rows = np.ones(len(y), bool)  # drop intercept groups without both classes
    for key in ("inter", "group"):
        values = rows[key][idx]
        for v in np.unique(values):
            m = values == v
            if y[m].min() == y[m].max():
                keep_rows &= ~m
    full, y, district = full[keep_rows].astype("float64"), y[keep_rows], rows["district"][idx][keep_rows]
    present = full.sum(axis=0) > 0
    present[-k:] = True
    full = full[:, present]
    model = sm.Logit(y, full)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cluster:
            res = model.fit(method="newton", maxiter=60, disp=0, cov_type="cluster", cov_kwds={"groups": district})
        else:
            res = model.fit(method="newton", maxiter=60, disp=0)
    return res.params[-k:], (res.bse[-k:] if cluster else None)


def within_auc(y, d, s) -> float:
    aucs, weights = [], []
    for district in np.unique(d):
        m = d == district
        pos = int(y[m].sum())
        if pos >= MIN_AUC_ROWS and (m.sum() - pos) >= MIN_AUC_ROWS:
            aucs.append(roc_auc_score(y[m], s[m]))
            weights.append(pos)
    return float(np.average(aucs, weights=weights)) if aucs else float("nan")


def thin(mask, limit, rng):
    idx = np.flatnonzero(mask)
    return np.sort(rng.choice(idx, limit, replace=False)) if len(idx) > limit else idx


def main(kind: str) -> None:
    rng = np.random.default_rng(SEED)
    rain = Rain()
    rows = modis_rows(rain) if kind == "modis" else s1_rows(rain)
    main_n, fit_n, test_n = (
        (MAIN_ROWS, FIT_ROWS, TEST_ROWS) if kind == "modis" else (S1_MAIN_ROWS, S1_FIT_ROWS, S1_TEST_ROWS)
    )
    rows["extra_main"] = (
        kind == "modis"
    )  # Sentinel-1 control is constant within a day, so its main effect is the day intercept
    n = len(rows["y"])
    flooded = {d: int(((rows["district"] == d) & (rows["y"] == 1)).sum()) for d in np.unique(rows["district"])}
    rows["group"] = np.where(
        np.isin(rows["district"], [d for d, k in flooded.items() if k >= MIN_DISTRICT_ROWS]), rows["district"], -1
    )
    groups = sorted(set(rows["group"].tolist()))
    units_all = np.unique(rows["inter"])
    size_matrix = rows["size_matrix"]
    size = size_matrix[rows["unit"], rows["district"]]
    n_units = size_matrix.shape[0]
    print(
        kind,
        n,
        "rows",
        int(rows["y"].sum()),
        "flooded",
        n_units,
        "events or episodes",
        len(groups),
        "groups",
        flush=True,
    )
    check = []

    # observed-share variable (per row) and its correlation with size
    if kind == "modis":
        obs_matrix = rows["obs_cache"]["obs"]
        obs_row = obs_matrix[rows["unit"], rows["district"]]
        alt_matrix = rows["obs_cache"]["flooded"]
        alt_size = alt_matrix[rows["unit"], rows["district"]]
        pairs_size, pairs_obs = size_matrix.ravel(), obs_matrix.ravel()
        good = np.isfinite(pairs_size) & (obs_matrix.ravel() > 0.2)
        check.append(
            (
                "corr(size z, observed share of district) over event-district pairs with >20% observed",
                float(np.corrcoef(pairs_size[good], pairs_obs[good])[0, 1]),
            )
        )
    else:
        obs_row = rows["obs_day"]
        ep_size = np.nanmean(size_matrix, axis=1)
        check.append(
            (
                "corr(episode mean size z, Laos-wide observed share of its days), 10 episodes",
                float(np.corrcoef(ep_size, rows["day_obs_by_episode"])[0, 1]),
            )
        )

    main_idx = thin(np.ones(n, bool), main_n, rng)
    coefficients = []

    def run(label, size_vector, extra, interaction=True):
        beta, se = fit(
            rows,
            main_idx,
            groups,
            units_all,
            size_vector[main_idx],
            None if extra is None else extra[main_idx],
            interaction,
            cluster=True,
        )
        names = ["hand", "river", "slope", "size"] + (["hand_x_size"] if interaction else [])
        names += [] if extra is None else (["control"] if rows["extra_main"] else []) + ["hand_x_control"]
        for name, b, s in zip(names, beta, se):
            coefficients.append(
                dict(
                    model=label, term=name, coef=float(b), se=float(s), lo89=float(b - Z89 * s), hi89=float(b + Z89 * s)
                )
            )
        print(label, [(nm, round(float(b), 3), round(float(s), 3)) for nm, b, s in zip(names, beta, se)], flush=True)

    run("rx5day_no_interaction", size, None, interaction=False)
    run("rx5day", size, None)
    if kind == "modis":
        run("flooded_share_alt", alt_size, None)
    run("rx5day_obs_control", size, obs_row)
    # placebo: event sizes shuffled across events (whole vectors), one clustered fit
    perm = rng.permutation(n_units)
    run("placebo_shuffled_clustered", size_matrix[perm][rows["unit"], rows["district"]], None)

    placebo_draws = []
    for r in range(N_PLACEBO):
        permutation = rng.permutation(n_units)
        shuffled = size_matrix[permutation][rows["unit"], rows["district"]]
        idx = thin(np.ones(n, bool), fit_n, rng)
        beta, _ = fit(rows, idx, groups, units_all, shuffled[idx], None, True)
        placebo_draws.append(float(beta[-1]))
    check.append(
        (
            "placebo interaction over shuffles: mean and sd",
            f"{np.mean(placebo_draws):.3f} {np.std(placebo_draws, ddof=1):.3f}",
        )
    )
    pd.DataFrame(coefficients).to_csv(RES / f"emergence-a-{kind}-coefficients.csv", index=False)

    # held-out within-district AUC, with and without the interaction (both keep the size main effect)
    auc_path = RES / f"emergence-a-{kind}-auc.csv"
    auc = pd.read_csv(auc_path).to_dict("records") if "--resume" in sys.argv and auc_path.exists() else []
    done = {(r["holdout"], r["split"]) for r in auc}
    for holdout in ("event", "block"):
        for split in range(N_SPLITS):
            if (holdout, split) in done:
                continue
            if holdout == "event":
                held = rng.random(n_units) < 0.3
                if not held.any() or held.all():
                    held[rng.integers(n_units)] = True
                test_mask = held[rows["unit"]]
            else:
                blocks = np.unique(rows["block"])
                test_mask = np.isin(rows["block"], blocks[rng.random(len(blocks)) < 0.3])
            train, test = thin(~test_mask, fit_n, rng), thin(test_mask, test_n, rng)
            record = dict(holdout=holdout, split=split)
            for label, interaction in (("without", False), ("with", True)):
                beta, _ = fit(rows, train, groups, units_all, size[train], None, interaction)
                hand, river, slope, sz = rows["hand"][test], rows["river"][test], rows["slope"][test], size[test]
                score = (
                    beta[0] * hand
                    + beta[1] * river
                    + beta[2] * slope
                    + beta[3] * sz
                    + (beta[4] * hand * sz if interaction else 0.0)
                )
                record[f"auc_{label}"] = within_auc(rows["y"][test], rows["district"][test], score)
            record["gain"] = record["auc_with"] - record["auc_without"]
            auc.append(record)
            pd.DataFrame(auc).to_csv(
                auc_path, index=False
            )  # saved after every split, so a restart loses one split at most
            print(record, flush=True)
    auc = pd.DataFrame(auc)
    auc.to_csv(RES / f"emergence-a-{kind}-auc.csv", index=False)
    for holdout in ("event", "block"):
        check.append((f"mean AUC gain, {holdout} split", float(auc[auc.holdout == holdout]["gain"].mean())))
    pd.DataFrame(check, columns=["check", "value"]).to_csv(RES / f"emergence-a-{kind}-checks.csv", index=False)
    print(check)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "modis")
