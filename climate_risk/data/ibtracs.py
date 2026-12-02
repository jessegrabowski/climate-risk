from pathlib import Path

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

    The file is returned as a path because its readers, CLIMADA's ``TCTracks.from_ibtracs_netcdf`` among them, open
    it themselves.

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
