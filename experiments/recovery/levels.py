"""
Recovery of loss levels (task 2 Dec c, step 2): yearly loss levels of the damage model (chance of a priced loss x skewed
size) from parameters, for the true parameters of a simulated dataset and for a refit.

The dollar curves use the chance and size models only; counts do not enter them (they are simulated and refitted too, for
the parameter table). Levels follow ``experiments/fiscal/curves.py``: per area, the 2014-23 rows with their observed
covariates, the year effect held at 2023, values stay in thousand US$ as fitted, so
true and refit are on the same scale.
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fiscal"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prior_predictive"))

import curves
import design as d

tail = d.tail
AREAS = {
    "LAO": ["LAO"],
    "CRI": ["CRI"],
    "NPL": ["NPL"],
    "BFA": ["BFA"],
    "MAR": ["MAR"],
    "IND": ["IND"],
    "sea": curves.scenarios.SEA,
}
WINDOW = (2014, 2023)
DRAWS = 1000
QUANTITIES = ("expected", "once_in_10", "once_in_100")
SIZE_SCALARS = ("sigma", "spread_slope", "skew")


def draws_from(posterior: xr.Dataset, design: d.Design, scalars: tuple[str, ...], n: int | None) -> dict:
    """Parameters as draws x ... arrays, ``n`` draws spread evenly over the chains (all if None)."""
    stacked = posterior.stack(s=("chain", "draw"))
    if n is not None:
        stacked = stacked.isel(s=np.linspace(0, stacked.sizes["s"] - 1, n).astype(int))
    out = {
        "country_effect": stacked["country_effect"].transpose("s", "ISO").sel(ISO=list(design.isos)).to_numpy(),
        "year_effect": stacked["year_effect"].transpose("s", "year").sel(year=design.years).to_numpy(),
        "beta": stacked["beta"].transpose("s", "feature").sel(feature=design.features).to_numpy(),
    }
    return out | {name: stacked[name].to_numpy() for name in scalars}


def one_draw(params: dict, index: int) -> dict:
    """One draw of ``draws_from`` kept as a single-draw (1 x ...) array."""
    return {k: v[[index]] for k, v in params.items()}


def from_truth(truth: dict, scalars: tuple[str, ...]) -> dict:
    """The layout of ``common.truth_of`` as single-draw arrays."""
    out = {k: truth[k][None] for k in ("country_effect", "year_effect", "beta")}
    return out | {name: np.array([truth[name]]) for name in scalars}


def damage_parts(size: dict, chance: dict, design: d.Design, rows: np.ndarray, held: bool) -> dict:
    """Chance, location, spread and skew of ln(loss) for ``rows``, draws x rows; ``held``: year effect of 2023."""
    X = design.X[rows]
    iso = design.iso_idx[rows]
    index = np.full(len(rows), len(design.years) - 1) if held else design.year_idx[rows]

    def linear(params):
        return params["country_effect"][:, iso] + params["year_effect"][:, index] + params["beta"] @ X.T

    mu = np.maximum(np.logaddexp(0.0, linear(size)), curves.scenarios.MIN_MU)
    spread = size["sigma"][:, None] * np.exp(size["spread_slope"][:, None] * (np.clip(mu, *tail.SPAN) - tail.CENTRE))
    return {"p": expit(linear(chance)), "mu": mu, "spread": spread, "alpha": size["skew"][:, None]}


def levels(size: dict, chance: dict, design: d.Design, region_years: int = curves.REGION_YEARS) -> list[dict]:
    """Per area and quantity: per-draw values (thousand US$) summarised, and the global 1981-2023 expected total."""
    curves.REGION_YEARS = region_years
    year = design.rows["year"].to_numpy()
    iso = design.rows["ISO"].to_numpy()
    out = []
    for area, members in AREAS.items():
        parts = []
        for member in members:
            if member not in set(design.isos):
                continue
            rows = np.flatnonzero((iso == member) & (year >= WINDOW[0]) & (year <= WINDOW[1]))
            parts.append((year[rows], damage_parts(size, chance, design, rows, held=True)))
        result = curves.country_levels(parts[0][1]) if len(parts) == 1 else curves.region_levels(parts)
        for quantity in QUANTITIES:
            values = result[quantity]["draws"]
            low, middle, high = np.quantile(values, [0.055, 0.5, 0.945])
            out.append(
                {"area": area, "quantity": quantity, "lb": low, "median": middle, "ub": high, "mean": values.mean()}
            )
    everything = np.arange(design.X.shape[0])
    total = np.zeros(len(size["sigma"]))
    for start in range(0, len(everything), 1000):
        rows = everything[start : start + 1000]
        part = damage_parts(size, chance, design, rows, held=False)
        total += (part["p"] * tail.expected_size(part)).sum(axis=1)
    low, middle, high = np.quantile(total, [0.055, 0.5, 0.945])
    out.append(
        {"area": "global", "quantity": "total_1981_2023", "lb": low, "median": middle, "ub": high, "mean": total.mean()}
    )
    return out


def pick_indices(posterior: xr.Dataset, axis: str, feature: str | None, n: int) -> list[int]:
    """Indices of ``n`` draws spread from the 1st to the 99th percentile of one parameter."""
    values = posterior[axis]
    if feature is not None:
        values = values.sel(feature=feature)
    order = np.argsort(values.stack(s=("chain", "draw")).to_numpy())
    return [int(order[round(q * (len(order) - 1))]) for q in np.linspace(0.01, 0.99, n)]


def pl_rows(rows: list[dict], **label) -> pl.DataFrame:
    return pl.DataFrame([{**label, **r} for r in rows])
