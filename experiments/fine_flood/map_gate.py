"""
Global gate for showing a flood-chance map (10 Dec 2026): computable for any country from global inputs only.
Inputs: GFD v3 footprint count, GADM district count, fit diagnostics (top-decile ratio, district check), GHS-POP shares.
``gate`` never raises on thin data: it returns a reason code. ``split_units`` splits a country into units by landmass.
Usage: ``pixi run python -I experiments/fine_flood/map_gate.py IDN PHL MYS ESP`` prints the automatic units.
"""

import math
import sys

from dataclasses import dataclass
from pathlib import Path

MIN_EVENTS, TOP_LO, TOP_HI, MAX_FILLED, MAX_NODATA, MIN_DISTRICTS = 20, 0.8, 1.25, 0.5, 0.5, 10
UNIT_POP_SHARE, SHOW_POP_SHARE, LOW_CHANCE = 0.05, 0.10, 0.005

NOTES = {
    "OK": "",
    "NO_FOOTPRINTS": "A flood-chance map isn't shown for {c}: no satellite floods are recorded here.",
    "FEW_DISTRICTS": "A flood-chance map isn't shown for {c}: it has too few districts to check the map against.",
    "FEW_FOOTPRINTS": "A flood-chance map isn't shown for {c}: the satellite record has too few floods here, and it misses flash floods.",
    "CV_FAIL": "A flood-chance map isn't shown for {c}: the map did not pass its check against held-out districts.",
    "TOP_DECILE": "A flood-chance map isn't shown for {c}: the map does not match the satellite record where flooding is most frequent.",
    "MOSTLY_FILLED": "A flood-chance map isn't shown for {c}: most of the map would be filled in by the model, not observed.",
    "MOSTLY_NO_DATA": "A flood-chance map isn't shown for {c}: the satellite record has no data for most of the country.",
}


@dataclass
class Evidence:
    """One unit's evidence; NaN means "not available"."""

    events: int
    n_districts: int
    top_ratio: float
    cv_gain_lo89: float  # lower end of the 89% interval of the district-check gain; NaN when the check could not run
    filled_share: float
    nodata_share: float


def gate(e: Evidence) -> tuple[bool, str, list[str]]:
    """Return (passed, headline code, all codes that apply). Never raises."""
    codes = []
    nan = lambda x: x is None or (isinstance(x, float) and math.isnan(x))  # noqa: E731
    if e.events <= 0:
        codes.append("NO_FOOTPRINTS")
    if e.n_districts < MIN_DISTRICTS:
        codes.append("FEW_DISTRICTS")
    if 0 < e.events < MIN_EVENTS:
        codes.append("FEW_FOOTPRINTS")
    if e.events > 0 and e.n_districts >= MIN_DISTRICTS and (nan(e.cv_gain_lo89) or e.cv_gain_lo89 <= 0):
        codes.append("CV_FAIL")
    if e.events > 0 and (nan(e.top_ratio) or not (TOP_LO <= e.top_ratio <= TOP_HI)):
        codes.append("TOP_DECILE")
    if not nan(e.filled_share) and e.filled_share > MAX_FILLED:
        codes.append("MOSTLY_FILLED")
    if not nan(e.nodata_share) and e.nodata_share > MAX_NODATA:
        codes.append("MOSTLY_NO_DATA")
    return (not codes), (codes[0] if codes else "OK"), codes


def split_units(districts, pop):  # type: ignore[no-untyped-def]
    """Split a country into units by landmass. ``districts``: GeoDataFrame (GADM), ``pop``: array of people per district.

    Returns an array of unit labels (0 = largest unit) per district. A landmass is a connected part of the dissolved geometry; one with at least
    UNIT_POP_SHARE of the people is a unit; smaller landmasses join the nearest unit.
    """
    import geopandas as gpd
    import numpy as np

    parts = (
        gpd.GeoSeries(districts.geometry.union_all(), crs=districts.crs)
        .explode(index_parts=False)
        .reset_index(drop=True)
    )
    pts = districts.geometry.representative_point()
    land = np.full(len(districts), -1)
    for i, part in enumerate(parts):
        land[np.asarray(part.buffer(1e-6).contains(pts))] = i
    miss = land < 0
    if miss.any():  # representative point outside every part (rare): nearest part
        for j in np.where(miss)[0]:
            land[j] = int(np.argmin([p.distance(pts.iloc[j]) for p in parts]))
    pop = np.asarray(pop, dtype="float64")
    tot = pop.sum() or 1.0
    by_land = {int(k): pop[land == k].sum() / tot for k in np.unique(land)}
    order = sorted(by_land, key=lambda k: -by_land[k])
    units = [k for k in order if by_land[k] >= UNIT_POP_SHARE] or [order[0]]
    label = {k: n for n, k in enumerate(units)}
    for k in order:
        if k not in label:
            d = [parts.iloc[k].distance(parts.iloc[u]) for u in units]
            label[k] = label[units[int(np.argmin(d))]]
    return np.array([label[int(k)] for k in land])


def main() -> None:
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common as c

    from climate_risk.data.gadm import load_units_in_country

    sh = pd.concat(
        [pd.read_csv(c.RESULTS / "district_shares.csv"), pd.read_csv(c.RESULTS / "district_shares_nafr.csv")]
    ).drop_duplicates("gid")
    for iso in sys.argv[1:]:
        d = load_units_in_country(iso, c.district_level(iso), c.CACHE).reset_index(drop=True)
        d = d[d.geometry.notna() & ~d.geometry.is_empty].reset_index(drop=True)
        pop = d["gid"].map(sh.set_index("gid")["pop2020"]).fillna(0).to_numpy()
        lab = split_units(d, pop)
        print(iso, "districts", len(d), "units", lab.max() + 1)
        for u in range(lab.max() + 1):
            m = lab == u
            x0, y0, x1, y1 = d.geometry[m].total_bounds
            print(
                f"  unit {u}: {m.sum()} districts, {pop[m].sum() / max(pop.sum(), 1):.1%} of people, box lon {x0:.1f}..{x1:.1f} lat {y0:.1f}..{y1:.1f}"
            )
        np.save(c.RESULTS / f"auto_units_{iso}.npy", lab)


if __name__ == "__main__":
    main()
