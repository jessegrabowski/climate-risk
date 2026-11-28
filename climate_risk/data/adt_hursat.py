"""
Satellite estimates of tropical cyclone intensity: ADT-HURSAT version 1 (NOAA NCEI Accession 0307249).

One NetCDF file per storm, named by its IBTrACS identifier, with an estimate about every three hours from 1978 to
2024. The same algorithm is applied to resampled geostationary infrared images throughout, which is what makes the
record usable for change over time. NCEI notes that it should not be used to determine the intensity of a single storm.
Estimates exist over water only. This is the release that follows Kossin et al. (2020, PNAS 117(22),
doi:10.1073/pnas.1920849117), who used a record of the same method ending in 2017.
"""

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data.source import DataSource

BUCKET = "https://storage.googleapis.com/noaa-ncei-ipg"
FILES_URL = f"{BUCKET}/datasets/hursat/adt/history-files"
FIRST_YEAR = 1978
LAST_YEAR = 2024
KNOT = 0.514444  # m/s

ADT_HURSAT_STORMS = DataSource(
    url=f"{BUCKET}/notebooks/data/hursat/adt/ADT-HURSAT_list_of_storm_id.csv",
    filename="adt_hursat_storm_ids.csv",
    license="NOAA/NCEI public data; no licence text is published with the dataset (checked on the retrieval date)",
    citation=(
        "Knapp, K. R., T. L. Olander, C. S. Velden, J. Gahtan and C. J. Schreck (2025). ADT-HURSAT, 1978-2024 "
        "(NCEI Accession 0307249). NOAA National Centers for Environmental Information. "
        "https://doi.org/10.25921/n6va-0b18"
    ),
    retrieved="2026-11-28",
)


def storm_file_url(sid: str) -> str:
    """Address of the history file of one storm."""
    return f"{FILES_URL}/{sid}.nc"


def read_storm_ids(path: Path) -> list[str]:
    """The storm identifiers listed by the publisher, from the first column of its CSV."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()[1:]
    return [name for line in lines if (name := line.split(",")[0].strip())]


def read_storm(path: Path) -> pl.DataFrame:
    """
    Read one storm's history file.

    Parameters
    ----------
    path : Path
        A file named ``<sid>.nc``.

    Returns
    -------
    fixes : DataFrame
        ``sid``, ``time`` (UTC), ``latitude``, ``longitude`` and ``wind_ms``, the satellite estimate of the strongest
        wind in m/s. Fixes without an estimate (over land, or missing, coded as a negative number) are left out.
    """
    with xr.open_dataset(path, engine="h5netcdf", decode_times=False) as data:
        dates, clocks = (np.char.strip(data[name].values.astype(str)) for name in ("Date", "Time"))
        wind = data["WindSpeed"].to_numpy().astype(float)
        latitude = data["Lat"].to_numpy().astype(float)
        longitude = data["Lon"].to_numpy().astype(float)

    frame = pl.DataFrame(
        {
            "sid": path.stem,
            "stamp": [f"{day} {clock:0>6}" for day, clock in zip(dates, clocks, strict=True)],
            "latitude": latitude,
            "longitude": longitude,
            "wind_ms": wind * KNOT,
        }
    )
    return (
        frame.filter(pl.col("wind_ms").is_finite() & (pl.col("wind_ms") > 0))
        .with_columns(pl.col("stamp").str.to_datetime("%Y%b%d %H%M%S").alias("time"))
        .select("sid", "time", "latitude", "longitude", "wind_ms")
    )
