from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from tqdm.auto import tqdm

from climate_risk.data.cache import builder_fingerprint, cached, polars_parquet
from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

BUCKET = "https://storage.googleapis.com/noaa-ncei-ipg"
LICENSE = "NOAA/NCEI public data. No license text is published with the dataset."
CITATION = (
    "Knapp, K. R., T. L. Olander, C. S. Velden, J. Gahtan and C. J. Schreck (2025). ADT-HURSAT, 1978-2024 "
    "(NCEI Accession 0307249). NOAA National Centers for Environmental Information. https://doi.org/10.25921/n6va-0b18"
)

RETRIEVED = "2026-12-01"

# One history file per storm, so the storms get a directory of their own.
FOLDER = "adt_hursat"

ADT_HURSAT_STORMS = DataSource(
    url=f"{BUCKET}/notebooks/data/hursat/adt/ADT-HURSAT_list_of_storm_id.csv",
    filename="ADT-HURSAT_list_of_storm_id.csv",
    license=LICENSE,
    citation=CITATION,
    retrieved=RETRIEVED,
)


def storm_source(sid: str) -> DataSource:
    """
    Declare the history file of one storm.

    Parameters
    ----------
    sid : str
        The storm's IBTrACS identifier, as the storm list gives it.

    Returns
    -------
    source : DataSource
        The storm's NetCDF file, named ``<sid>.nc``.
    """
    return DataSource(
        url=f"{BUCKET}/datasets/hursat/adt/history-files/{sid}.nc",
        filename=f"{sid}.nc",
        license=LICENSE,
        citation=CITATION,
        retrieved=RETRIEVED,
    )


def transform_storm_list(text: str) -> list[str]:
    """
    Read the storm identifiers from the published storm list.

    Parameters
    ----------
    text : str
        The list's CSV, whose first column holds each storm's IBTrACS identifier padded with spaces.

    Returns
    -------
    sids : list of str
        Each identifier once, in the order first listed. A storm that crossed between basins is listed once per
        basin under the same identifier.
    """
    rows = text.removeprefix("\ufeff").splitlines()[1:]

    return list(dict.fromkeys(sid for row in rows if (sid := row.split(",")[0].strip())))


def transform_adt_hursat_storm(raw: xr.Dataset, sid: str) -> pl.DataFrame:
    """
    Read one storm's satellite intensity estimates into one row per fix.

    Parameters
    ----------
    raw : Dataset
        The storm's history file, one record per fix along ``numRecs``.
    sid : str
        The storm's IBTrACS identifier.

    Returns
    -------
    fixes : DataFrame
        ``sid``, ``time`` in UTC, and the published ``Lat``, ``Lon``, ``WindSpeed`` in knots and ``MSLP`` in hPa. A
        clock past midnight rolls into the next day. An estimate the file does not hold, such as one over land, is null.
    """
    dates, clocks = (np.char.strip(raw[name].to_numpy().astype(str)) for name in ("Date", "Time"))
    hhmmss = clocks.astype(int)
    since_midnight = (hhmmss // 10000 * 3600 + hhmmss // 100 % 100 * 60 + hhmmss % 100).astype("timedelta64[s]")
    measures = {
        name: pl.Series(name, raw[name].to_numpy(), nan_to_null=True) for name in ("Lat", "Lon", "WindSpeed", "MSLP")
    }

    return pl.DataFrame(
        {
            "sid": sid,
            "time": pl.Series(dates).str.to_date("%Y%b%d").cast(pl.Datetime("us"))
            + pl.Series(since_midnight.astype("timedelta64[us]")),
            **measures,
        }
    )


def load_adt_hursat(cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load ADT-HURSAT's satellite estimates of tropical cyclone intensity, one row per fix of every listed storm.

    The storm files download into ``adt_hursat/`` under ``cache_dir``, one request per storm.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download every file again and rebuild the cache. Default False.

    Returns
    -------
    fixes : DataFrame
        See :func:`transform_adt_hursat_storm`, sorted by ``sid`` and ``time``.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.adt_hursat import load_adt_hursat

        fixes = load_adt_hursat(Path("data"))
    """
    folder = cache_dir / FOLDER

    def build() -> pl.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        listing = fetch(ADT_HURSAT_STORMS, folder, force=force_reload)
        storms: list[pl.DataFrame] = []
        for sid in tqdm(transform_storm_list(listing.read_text(encoding="utf-8")), desc="ADT-HURSAT storms"):
            with xr.open_dataset(fetch(storm_source(sid), folder, force=force_reload), engine="h5netcdf") as raw:
                storms.append(transform_adt_hursat_storm(raw, sid))

        return pl.concat(storms).sort("sid", "time")

    reading = builder_fingerprint(
        build, transform_storm_list, transform_adt_hursat_storm, storm_source, ADT_HURSAT_STORMS
    )
    return cached(cache_dir, "adt_hursat", build, polars_parquet(), params={"reading": reading}, force=force_reload)
