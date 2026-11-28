import numpy as np
import pytest
import xarray as xr

from climate_risk.data.cmip6_tas import (
    HISTORICAL_YEARS,
    VARIABLE,
    annual_field,
    global_mean,
    plan_requests,
    years_of,
)


def block(model: str, experiment: str, years: tuple[int, ...]) -> dict:
    return {
        "variable": [VARIABLE],
        "temporal_resolution": ["monthly"],
        "model": [model],
        "experiment": [experiment],
        "year": [str(year) for year in years],
    }


def test_only_pairs_with_every_year_are_requested():
    constraints = [block("a", "historical", HISTORICAL_YEARS), block("b", "historical", HISTORICAL_YEARS[:5])]

    plan, missing = plan_requests(constraints, [("a", "historical"), ("b", "historical"), ("c", "ssp5_8_5")])

    assert [request["model"] for request in plan] == ["a"]
    assert missing == [("b", "historical"), ("c", "ssp5_8_5")]


def test_global_mean_weights_by_area():
    values = np.zeros((12, 2, 1))
    values[:, 1, 0] = 3.0  # the row at 60 degrees has half the weight of the equator
    field = xr.DataArray(values, coords={"lat": [0.0, 60.0], "lon": [0.0]}, dims=("time", "lat", "lon"))

    assert global_mean(field, np.full(12, 2000)).sel(year=2000).item() == pytest.approx(1.0)


def test_an_incomplete_year_is_rejected():
    field = xr.DataArray(np.zeros((11, 1, 1)), coords={"lat": [0.0], "lon": [0.0]}, dims=("time", "lat", "lon"))

    with pytest.raises(ValueError, match="months"):
        global_mean(field, np.full(11, 2000))


@pytest.mark.parametrize(
    ("calendar", "offsets"),
    [
        ("360_day", [15.0, 345.0, 375.0]),
        ("noleap", [15.0, 350.0, 380.0]),
        ("proleptic_gregorian", [15.0, 350.0, 381.0]),
    ],
)
def test_years_are_read_in_each_calendar(calendar, offsets):
    assert years_of(np.array(offsets), "days since 2000-01-01", calendar).tolist() == [2000, 2000, 2001]


def test_annual_field_averages_months_and_recentres_longitude():
    values = np.tile(np.arange(12.0)[:, None, None], (1, 1, 2))
    values[:, :, 1] += 100.0  # the column at 270 degrees east
    field = xr.DataArray(values, coords={"lat": [0.0], "lon": [10.0, 270.0]}, dims=("time", "lat", "lon"))

    yearly = annual_field(field, np.full(12, 2000))

    assert yearly["longitude"].to_numpy().tolist() == [-90.0, 10.0]
    assert yearly.sel(year=2000, latitude=0.0).to_numpy().tolist() == [105.5, 5.5]
