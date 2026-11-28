"""
Task 2026-11-27b, part 1: the physical earthquake record and what EM-DAT lists of it.

Physical: USGS ComCat earthquakes 1981-2025, magnitude >= 6.0, depth <= 70 km, with at least 100,000 people (GHS-POP,
nearest epoch, summed onto a 0.05-degree lattice) within 50 km of the epicentre. Such a quake counts for the country
holding most of those people, and also for any other country with at least 100,000 of its own within the radius.
Countries are GADM polygons rasterised on the same lattice.

Recorded: EM-DAT earthquakes matched one to one to a physical (quake, country) pair of the same country and within
3 days. EM-DAT rows without a day are matched within the same month, without a month within the same year. Closest
dates are matched first, then the pair with more people exposed.

Usage: ``pixi run python experiments/recording_anchor/earthquakes.py``
Output: data/processed/covariates/quake_pairs.parquet and results/2026-11-27b-earthquake-anchor/*.csv
"""

import datetime as dt
import logging

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl

from rasterio.features import rasterize
from rasterio.transform import from_origin

from climate_risk.data.global_population import nearest_epoch, population_on_lattice
from climate_risk.data.usgs import load_comcat_earthquakes
from climate_risk.data_functions.emdat_processing import load_emdat_events

CACHE = Path("data")
COVARIATES = CACHE / "processed" / "covariates"
RESULTS = Path("results/2026-11-27b-earthquake-anchor")
STEP = 0.05
WIDTH, HEIGHT = 7200, 3600
LON = -180 + (np.arange(WIDTH) + 0.5) * STEP
LAT = 90 - (np.arange(HEIGHT) + 0.5) * STEP
RADIUS_KM = 50.0
EARTH_KM = 6371.0
MIN_PEOPLE = 100_000
DAYS = 3
_log = logging.getLogger("earthquake_anchor")


def population(epoch: int) -> np.ndarray:
    """People per 0.05-degree pixel for one epoch, cached."""
    path = COVARIATES / f"population_005deg_{epoch}.npy"
    if not path.exists():
        _log.info("summing GHS-POP %d", epoch)
        np.save(path, population_on_lattice(epoch, LON, LAT, CACHE).astype(np.float32))
    return np.load(path)  # type: ignore[no-any-return]


def country_raster() -> tuple[np.ndarray, np.ndarray]:
    """Country index per pixel (-1 for none) and the ISO code of each index."""
    countries = gpd.read_file(COVARIATES / "global" / "boundaries_country.gpkg").reset_index(drop=True)
    transform = from_origin(-180, 90, STEP, STEP)
    shapes = [(geometry, index) for index, geometry in enumerate(countries.geometry)]
    options = {"out_shape": (HEIGHT, WIDTH), "transform": transform, "fill": -1, "dtype": "int16"}
    touched = rasterize(shapes, all_touched=True, **options)  # coasts whose pixel centre is at sea
    centre = rasterize(shapes, **options)
    return np.where(centre >= 0, centre, touched), countries["GID_0"].to_numpy()


def exposed(
    lat: float, lon: float, people: np.ndarray, country: np.ndarray, n: int, radius_km: float = RADIUS_KM
) -> np.ndarray:
    """People within the radius of a point, per country index."""
    reach = np.degrees(radius_km / EARTH_KM)
    rows = np.flatnonzero(np.abs(LAT - lat) <= reach + STEP)
    if len(rows) == 0:
        return np.zeros(n)
    widest = np.cos(np.radians(min(np.abs(LAT[rows]).max(), 89.9)))
    half = int(np.ceil(reach / widest / STEP)) + 1
    centre = int((lon + 180) / STEP)
    cols = np.arange(centre - half, centre + half + 1) % WIDTH
    phi, phi0 = np.radians(LAT[rows])[:, None], np.radians(lat)
    dlon = np.radians(LON[cols] - lon)[None, :]
    chord = np.sin((phi - phi0) / 2) ** 2 + np.cos(phi) * np.cos(phi0) * np.sin(dlon / 2) ** 2
    near = 2 * EARTH_KM * np.arcsin(np.sqrt(chord)) <= radius_km
    window = np.ix_(rows, cols)
    index, values = country[window][near], people[window][near]
    return np.bincount(index[index >= 0], weights=values[index >= 0], minlength=n)


def physical_pairs(
    quakes: pl.DataFrame, radius_km: float = RADIUS_KM, min_people: float = MIN_PEOPLE
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Exposure of every quake, the (quake, country) pairs that count, and every pair with anyone within the radius."""
    country, isos = country_raster()
    per_quake, pairs, anyone = [], [], []
    loaded: tuple[int, np.ndarray] | None = None
    for quake in quakes.sort("year").iter_rows(named=True):
        epoch = nearest_epoch(quake["year"])
        if loaded is None or loaded[0] != epoch:
            loaded = (epoch, population(epoch))
        people = exposed(quake["latitude"], quake["longitude"], loaded[1], country, len(isos), radius_km)
        total = float(people.sum())
        keep = {key: quake[key] for key in ("id", "date", "year", "magnitude", "depth_km", "latitude", "longitude")}
        per_quake.append({**keep, "people_50km": total})
        for index in np.flatnonzero(people > 0):
            anyone.append({"date": quake["date"], "ISO": str(isos[index]), "people_50km": total})
        if total < min_people:
            continue
        largest = int(people.argmax())
        for index in np.flatnonzero((people >= min_people) | (np.arange(len(isos)) == largest)):
            pairs.append(
                {**keep, "ISO": str(isos[index]), "people_country": float(people[index]), "people_50km": total}
            )
    return pl.DataFrame(per_quake), pl.DataFrame(pairs), pl.DataFrame(anyone)


def recorded_earthquakes() -> pl.DataFrame:
    """EM-DAT earthquakes 1981-2025 with the day, month and year they started."""
    events = load_emdat_events(CACHE).filter(
        (pl.col("Disaster Type") == "Earthquake") & pl.col("date").dt.year().is_between(1981, 2025)
    )
    rows = []
    for event in events.iter_rows(named=True):
        year, month, day = event["date"].year, event["Start Month"], event["Start Day"]
        exact = dt.date(year, month, day) if month is not None and day is not None else None
        rows.append(
            {
                "disno": event["DisNo."],
                "ISO": event["ISO"],
                "year": year,
                "month": month,
                "day": exact,
                "deaths": event["Deaths"],
                "emdat_magnitude": event["Magnitude"],
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def match(pairs: pl.DataFrame, recorded: pl.DataFrame) -> dict[int, int]:
    """One-to-one matches {pair row: recorded row}, closest dates first, then most people exposed."""
    candidates = []
    by_country: dict[str, list[tuple[int, dict]]] = {}
    for p, pair in enumerate(pairs.iter_rows(named=True)):
        by_country.setdefault(pair["ISO"], []).append((p, pair))
    for r, event in enumerate(recorded.iter_rows(named=True)):
        for p, pair in by_country.get(event["ISO"], []):
            if event["day"] is not None:
                gap = abs((pair["date"] - event["day"]).days)
                if gap > DAYS:
                    continue
            elif pair["year"] != event["year"] or (event["month"] is not None and pair["date"].month != event["month"]):
                continue
            else:
                gap = DAYS + 1  # a dated match is always preferred
            candidates.append((gap, -pair["people_country"], p, r))
    matched: dict[int, int] = {}
    used: set[int] = set()
    for _, _, p, r in sorted(candidates):
        if p not in matched and r not in used:
            matched[p] = r
            used.add(r)
    return matched


def unmatched_reasons(unmatched: pl.DataFrame, pairs: pl.DataFrame, anyone: pl.DataFrame) -> pl.DataFrame:
    """Why each unmatched EM-DAT earthquake has no partner, by the first reason that applies."""
    reasons = []
    for event in unmatched.iter_rows(named=True):
        window = pl.col("ISO") == event["ISO"]
        if event["day"] is not None:
            window &= (pl.col("date") - pl.lit(event["day"])).dt.total_days().abs() <= DAYS
        else:
            window &= pl.col("date").dt.year() == event["year"]
        if pairs.filter(window).height:
            reason = "physical quake exists but is matched to another EM-DAT row"
        elif (near := anyone.filter(window)).height:
            if near["people_50km"].max() < MIN_PEOPLE:
                reason = "catalogue quake nearby, under 100,000 people within 50 km"
            else:
                reason = "catalogue quake nearby, counted for a neighbouring country"
        else:
            reason = "no catalogue quake (M6+, 70 km) with this country's people within 50 km"
        small = event["emdat_magnitude"] is not None and event["emdat_magnitude"] < 6
        reasons.append({"reason": reason, "magnitude_below_6": small, "deaths": event["deaths"]})
    return (
        pl.DataFrame(reasons, infer_schema_length=None)
        .group_by("reason")
        .agg(
            pl.len().alias("rows"),
            pl.col("magnitude_below_6").sum(),
            (pl.col("deaths") >= 100).sum().alias("deaths_100_plus"),
        )
        .sort("rows", descending=True)
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    quakes = load_comcat_earthquakes(CACHE)
    per_quake, pairs, anyone = physical_pairs(quakes)
    recorded = recorded_earthquakes()
    matched = match(pairs, recorded)

    deaths = [None] * pairs.height
    disno = [None] * pairs.height
    for p, r in matched.items():
        deaths[p], disno[p] = recorded["deaths"][r], recorded["disno"][r]
    pairs = pairs.with_columns(
        pl.Series("disno", disno, dtype=pl.String), pl.Series("deaths", deaths, dtype=pl.Float64)
    ).with_columns(pl.col("disno").is_not_null().alias("recorded"))
    pairs.write_parquet(COVARIATES / "quake_pairs.parquet")
    per_quake.write_parquet(COVARIATES / "quake_exposure.parquet")

    decade = (pl.col("year") // 10 * 10).alias("decade")
    catalogue = (
        per_quake.group_by(decade)
        .agg(
            pl.col("year").n_unique().alias("years"),
            pl.len().alias("quakes"),
            (pl.col("magnitude") >= 7).sum().alias("magnitude_7_plus"),
            (pl.col("people_50km") >= MIN_PEOPLE).sum().alias("with_100k_people"),
        )
        .join(
            pairs.group_by(decade).agg(
                pl.len().alias("physical_pairs"),
                pl.col("recorded").sum().alias("recorded"),
                (pl.col("deaths") >= 100).sum().alias("deaths_100_plus"),
            ),
            on="decade",
        )
        .join(recorded.group_by(decade).agg(pl.len().alias("emdat_earthquakes")), on="decade")
        .sort("decade")
        .with_columns((pl.col("quakes") / pl.col("years")).alias("quakes_per_year"))
    )
    catalogue.write_csv(RESULTS / "by_decade.csv")

    unmatched = recorded.with_row_index().filter(~pl.col("index").is_in(list(matched.values())))
    overview = {
        "catalogue_quakes": per_quake.height,
        "with_100k_people": per_quake.filter(pl.col("people_50km") >= MIN_PEOPLE).height,
        "physical_pairs": pairs.height,
        "countries": pairs["ISO"].n_unique(),
        "emdat_earthquakes": recorded.height,
        "emdat_matched": len(matched),
        "emdat_without_day": recorded["day"].null_count(),
        "unmatched": unmatched.height,
        "unmatched_magnitude_below_6": unmatched.filter(pl.col("emdat_magnitude") < 6).height,
        "unmatched_magnitude_blank": unmatched["emdat_magnitude"].null_count(),
        "unmatched_with_100_deaths": unmatched.filter(pl.col("deaths") >= 100).height,
    }
    pl.DataFrame([overview]).write_csv(RESULTS / "matching.csv")
    reasons = unmatched_reasons(unmatched, pairs, anyone)
    reasons.write_csv(RESULTS / "unmatched_reasons.csv")
    pl.Config.set_tbl_cols(12)
    pl.Config.set_fmt_str_lengths(80)
    print(reasons)
    print(catalogue, overview, sep="\n", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
