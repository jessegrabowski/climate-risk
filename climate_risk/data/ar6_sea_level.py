import shutil
import zipfile

from pathlib import Path

import xarray as xr

from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

# The regional projections with vertical land motion, combined across workflows into the two confidence levels
# of AR6 WG1 chapter 9.
AR6_SEA_LEVEL = DataSource(
    url="https://zenodo.org/records/6382554/files/ar6-regional-confidence.zip",
    filename="ar6-regional-confidence.zip",
    license="CC BY 4.0",
    citation=(
        "Garner, G. G., T. Hermans, R. E. Kopp, A. B. A. Slangen, T. L. Edwards, A. Levermann, S. Nowicki, M. D. "
        "Palmer, C. Smith, B. Fox-Kemper, H. T. Hewitt, C. Xiao, et al. (2021). IPCC AR6 Sea Level Projections. "
        "Version 20210809, https://doi.org/10.5281/zenodo.5914709. With Fox-Kemper, B., et al. (2021), Ocean, "
        "Cryosphere and Sea Level Change, in Climate Change 2021: The Physical Science Basis, "
        "https://doi.org/10.1017/9781009157896.011, and Kopp, R. E., et al. (2023), The Framework for Assessing "
        "Changes To Sea-level (FACTS) v1.0, Geosci. Model Dev., 16, 7461-7489, https://doi.org/10.5194/gmd-16-7461-2023"
    ),
    retrieved="2026-12-09",
)

FOLDER = "ar6_sea_level"
ROOT = "ar6-regional-confidence/regional/confidence_output_files"

# The scenarios each confidence level is published for. A tlim scenario holds warming at the named level, in degrees.
SCENARIOS = {
    "medium": (
        "ssp119",
        "ssp126",
        "ssp245",
        "ssp370",
        "ssp585",
        "tlim1.5win0.25",
        "tlim2.0win0.25",
        "tlim3.0win0.25",
        "tlim4.0win0.25",
        "tlim5.0win0.25",
    ),
    "low": ("ssp126", "ssp245", "ssp585"),
}
COMPONENTS = ("total", "AIS", "GIS", "glaciers", "landwaterstorage", "oceandynamics", "verticallandmotion")


def projection_member(confidence: str, scenario: str, component: str) -> str:
    """
    Name the file inside the archive that holds one projection.

    Parameters
    ----------
    confidence : str
        ``"medium"`` or ``"low"``.
    scenario : str
        One of the scenarios ``SCENARIOS`` lists for ``confidence``.
    component : str
        One of ``COMPONENTS``. ``total`` is the relative sea-level change, every other component summed.

    Returns
    -------
    member : str
        The path inside ``ar6-regional-confidence.zip``.
    """
    if confidence not in SCENARIOS:
        raise ValueError(f"The confidence is one of {', '.join(SCENARIOS)}, not {confidence!r}")
    if scenario not in SCENARIOS[confidence]:
        raise ValueError(
            f"The {confidence} confidence projections cover {', '.join(SCENARIOS[confidence])}, not {scenario!r}"
        )
    if component not in COMPONENTS:
        raise ValueError(f"The component is one of {', '.join(COMPONENTS)}, not {component!r}")

    level = f"{confidence}_confidence"
    return f"{ROOT}/{level}/{scenario}/{component}_{scenario}_{level}_values.nc"


def transform_ar6_sea_level(raw: xr.Dataset) -> xr.DataArray:
    """
    Take the sea-level change from one projection file, with each location's position as its coordinates.

    Parameters
    ----------
    raw : Dataset
        One ``*_values.nc`` file, holding ``sea_level_change`` along ``quantiles``, ``years`` and ``locations``, and
        ``lat`` and ``lon`` along ``locations``.

    Returns
    -------
    change : DataArray
        ``sea_level_change`` as published, in millimeters relative to 1995-2014, along ``quantiles`` (0 to 1),
        ``years`` (every tenth year from 2020) and ``locations`` (the tide gauge or grid point's PSMSL-style id). The
        file's fill value is NaN. ``lat`` and ``lon`` are coordinates along ``locations``.
    """
    return raw["sea_level_change"].assign_coords(lat=raw["lat"], lon=raw["lon"])


def load_ar6_sea_level(
    confidence: str, scenario: str, component: str, cache_dir: Path, *, force_reload: bool = False
) -> xr.DataArray:
    """
    Load one of the IPCC AR6 regional relative sea-level projections at every location, for every quantile and year.

    The archive of all the projections, 9.2 GB, is downloaded from Zenodo into ``ar6_sea_level/`` under ``cache_dir``
    on first use. The file a call asks for, 0.1 to 0.2 GB, is unpacked beside it once and read from there, and the
    values are read as they are used. A file at every quantile is about 0.8 GB in memory, so select a quantile first.

    Parameters
    ----------
    confidence : str
        ``"medium"`` or ``"low"``. Low confidence adds ice-sheet processes, such as marine ice cliff instability,
        whose likelihood is poorly known, and runs to 2300.
    scenario : str
        One of the scenarios ``SCENARIOS`` lists for ``confidence``.
    component : str
        One of ``COMPONENTS``, ``"total"`` for the relative sea-level change.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download the archive again and unpack the file again. Default False.

    Returns
    -------
    change : DataArray
        See :func:`transform_ar6_sea_level`.

    Examples
    --------
    The median rise by 2100 under SSP2-4.5, in meters:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.ar6_sea_level import load_ar6_sea_level

        change = load_ar6_sea_level("medium", "ssp245", "total", Path("data"))
        rise = change.sel(quantiles=0.5, years=2100).load() / 1000
    """
    member = projection_member(confidence=confidence, scenario=scenario, component=component)
    folder = cache_dir / FOLDER
    archive = fetch(AR6_SEA_LEVEL, folder, force=force_reload)

    unpacked = folder / Path(member).name
    if force_reload or not unpacked.exists():
        # Unpacked to a partial name first, so an interrupted copy is never read as the file.
        partial = unpacked.with_suffix(".nc.part")
        with zipfile.ZipFile(archive) as members, members.open(member) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(unpacked)

    return transform_ar6_sea_level(xr.open_dataset(unpacked, engine="h5netcdf"))
