from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data.cache import builder_fingerprint, cached, polars_parquet
from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

# NOAA rewrites this file in place as storms are added and revised, keeping the version and the filename.
IBTRACS = DataSource(
    url=(
        "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
        "v04r01/access/netcdf/IBTrACS.ALL.v04r01.nc"
    ),
    filename="IBTrACS.ALL.v04r01.nc",
    license="NOAA: the data may be redistributed and used without restriction (the file's own license attribute).",
    citation=(
        "Knapp, K. R. et al. (2010), The International Best Track Archive for Climate Stewardship (IBTrACS). "
        "Bulletin of the American Meteorological Society 91, 363-376. https://doi.org/10.1175/2009BAMS2755.1. "
        "Data: NOAA National Centers for Environmental Information, version v04r01, https://doi.org/10.25921/82ty-9e16"
    ),
    retrieved="2026-12-01",
)


def ibtracs_tracks(cache_dir: Path, *, force_reload: bool = False) -> Path:
    """
    Return the IBTrACS all-basin best-track file, downloading it if it is not there.

    CLIMADA's ``TCTracks.from_ibtracs_netcdf`` reads the file itself. :func:`load_ibtracs` reads it into a frame.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again. NOAA updates the file under the same name, so a cached copy holds the storms published when it
        was downloaded. Default False.

    Returns
    -------
    path : Path
        The NetCDF file, one row per storm along ``storm`` and one column per track point along ``date_time``.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        import xarray as xr

        from climate_risk.data.ibtracs import ibtracs_tracks

        tracks = xr.open_dataset(ibtracs_tracks(Path("data")))
    """
    return fetch(IBTRACS, cache_dir, force=force_reload)


def transform_ibtracs(raw: xr.Dataset) -> pl.DataFrame:
    """
    Flatten the storm-by-point track file into one row per track point, dropping the padding after each storm's last
    point.

    Parameters
    ----------
    raw : Dataset
        The published file, with per-storm variables along ``storm`` and per-point variables along ``storm`` and
        ``date_time``.

    Returns
    -------
    points : DataFrame
        One row per track point, sorted by ``sid`` and ``time``. ``sid``, ``name``, ``season`` and ``track_type``
        repeat the storm's values. ``basin``, ``lat``, ``usa_wind`` and ``wmo_wind`` are as published, ``time`` is
        rounded to the second, and ``lon`` is wrapped into -180 to 180 degrees. A wind an agency did not report is null.
    """
    time = raw["time"].to_numpy()
    observed = ~np.isnat(time)
    storm_of_point = np.broadcast_to(np.arange(raw.sizes["storm"])[:, None], time.shape)[observed]

    def per_storm(name: str) -> np.ndarray:
        return raw[name].to_numpy()[storm_of_point]

    def per_point(name: str) -> np.ndarray:
        return raw[name].to_numpy()[observed]

    points = pl.DataFrame(
        {
            "sid": np.char.decode(per_storm("sid"), "utf-8"),
            "name": np.char.decode(per_storm("name"), "utf-8"),
            "season": per_storm("season").astype("int32"),
            "track_type": np.char.decode(per_storm("track_type"), "utf-8"),
            "basin": np.char.decode(per_point("basin"), "utf-8"),
            "time": time[observed],
            **{
                name: pl.Series(name, per_point(name), nan_to_null=True)
                for name in ("lat", "lon", "usa_wind", "wmo_wind")
            },
        }
    )

    # The file stores time as float days since 1858, and decoding it leaves microseconds off the published minute.
    return points.with_columns(pl.col("time").dt.round("1s"), (pl.col("lon") + 180) % 360 - 180).sort("sid", "time")


def load_ibtracs(cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load the IBTrACS all-basin best tracks as one row per track point.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache. NOAA updates the file under the same name, so a cached frame holds the
        storms published when it was built. Default False.

    Returns
    -------
    points : DataFrame
        See :func:`transform_ibtracs`. Every track type is kept, spur fragments and provisional storms included.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.ibtracs import load_ibtracs

        points = load_ibtracs(Path("data"))
    """

    def build() -> pl.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        with xr.open_dataset(ibtracs_tracks(cache_dir, force_reload=force_reload)) as raw:
            return transform_ibtracs(raw)

    reading = builder_fingerprint(build, transform_ibtracs, IBTRACS)
    return cached(cache_dir, "ibtracs", build, polars_parquet(), params={"reading": reading}, force=force_reload)
