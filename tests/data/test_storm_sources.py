import zipfile

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data import adt_hursat, gtsm


def test_read_storm_keeps_fixes_with_a_wind_estimate_and_converts_knots(tmp_path: Path) -> None:
    path = tmp_path / "2005236N23285.nc"
    xr.Dataset(
        {
            "Date": ("numRecs", np.array(["2005AUG23", "2005AUG24", "2005AUG24"], dtype="S9")),
            "Time": ("numRecs", np.array(["174500", "024500", "060013"], dtype="S6")),
            "WindSpeed": ("numRecs", np.array([30.0, np.nan, -99.5])),
            "Lat": ("numRecs", np.array([23.1, 23.6, 23.8])),
            "Lon": ("numRecs", np.array([-75.1, -76.0, -76.2])),
        }
    ).to_netcdf(path, engine="h5netcdf")

    fixes = adt_hursat.read_storm(path)

    assert fixes.height == 1
    row = fixes.row(0, named=True)
    assert row["sid"] == "2005236N23285"
    assert row["time"] == datetime(2005, 8, 23, 17, 45)
    assert row["wind_ms"] == pytest.approx(30 * adt_hursat.KNOT)


def test_read_storm_ids_takes_the_first_column(tmp_path: Path) -> None:
    path = tmp_path / "ids.csv"
    path.write_text("﻿ADT-HURSAT SID ,ALT SID\n1978151N15260  ,   \n2005236N23285  ,x\n", encoding="utf-8")

    assert adt_hursat.read_storm_ids(path) == ["1978151N15260", "2005236N23285"]


def test_surge_request_asks_for_one_year_of_the_reanalysis() -> None:
    request = gtsm.gtsm_surge_request(2005)

    assert request["year"] == ["2005"]
    assert request["experiment"] == "reanalysis"
    assert len(request["month"]) == 12


def test_read_surge_archive_joins_the_months_in_time_order(tmp_path: Path) -> None:
    archive = tmp_path / "surge.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for month, level in ((2, 2.0), (1, 1.0)):
            file = tmp_path / f"surge_{month:02d}.nc"
            xr.Dataset(
                {"surge": (("time", "stations"), np.full((2, 3), level))},
                coords={
                    "time": pd.date_range(f"2005-{month:02d}-01", periods=2),
                    "stations": [0, 1, 2],
                    "station_x_coordinate": ("stations", [10.0, 11.0, 12.0]),
                    "station_y_coordinate": ("stations", [50.0, 51.0, 52.0]),
                },
            ).to_netcdf(file)
            bundle.write(file, file.name)

    surge = gtsm.read_surge_archive(archive)

    assert surge.sizes == {"time": 4, "stations": 3}
    np.testing.assert_allclose(surge.to_numpy()[:, 0], [1.0, 1.0, 2.0, 2.0])
    assert surge["station_y_coordinate"].to_numpy().tolist() == [50.0, 51.0, 52.0]
