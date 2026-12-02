import numpy as np
import pandas as pd
import xarray as xr

from climate_risk.data.chirps import annual_extremes, daily_url, pentad_totals, pentad_url


def days(start: str, periods: int, values) -> xr.DataArray:
    time = pd.date_range(start, periods=periods)
    return xr.DataArray(values, dims="time", coords={"time": time})


def test_urls_name_the_date_and_the_pentad():
    assert daily_url(pd.Timestamp("2001-03-04")).endswith("/2001/chirps-v3.0.rnl.2001.03.04.tif")
    assert pentad_url(2001, 3, 6).endswith("chirps-v3.0.2001.03.6.cog")


def test_the_sixth_pentad_runs_to_the_end_of_the_month():
    daily = days("2001-01-01", 31, np.ones(31))

    totals = pentad_totals(daily)

    assert totals.to_numpy().tolist() == [5, 5, 5, 5, 5, 6]


def test_the_five_day_window_does_not_cross_new_year():
    values = np.zeros(365)
    values[-2:] = 10.0  # the last two days of the year only
    daily = days("2001-01-01", 365, values)

    extremes = annual_extremes(daily)

    assert float(extremes["precip_total"]) == 20.0
    assert float(extremes["rx5day"]) == 20.0
