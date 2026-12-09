from pathlib import Path

import numpy as np
import rasterio
import xarray as xr

from rasterio.transform import Affine

from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

# Each instance: its open bucket on AWS, its resolution in arc seconds as the tile names give it, and the folder its
# tiles are kept in.
INSTANCES = {
    "GLO-30": ("https://copernicus-dem-30m.s3.amazonaws.com", 10, "copernicus_dem_30"),
    "GLO-90": ("https://copernicus-dem-90m.s3.amazonaws.com", 30, "copernicus_dem_90"),
}

LICENSE = (
    "Copernicus DEM licence (free and open; reproduction, distribution and modification allowed). Notice required: "
    "(c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European "
    "Union and ESA; all rights reserved. "
    "https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM.html"
)
CITATION = (
    "European Space Agency, Airbus (2022). Copernicus DEM. https://doi.org/10.5270/ESA-c5d3d65. Tiles from the AWS "
    "Open Data Registry, https://registry.opendata.aws/copernicus-dem"
)
RETRIEVED = "2026-12-09"


def _check_instance(instance: str) -> tuple[str, int, str]:
    if instance not in INSTANCES:
        raise ValueError(f"The instance is one of {', '.join(INSTANCES)}, not {instance!r}")
    return INSTANCES[instance]


def tile_name(instance: str, latitude: int, longitude: int) -> str:
    """
    Name the tile whose south-west corner is at a whole degree, as the bucket names it.

    Parameters
    ----------
    instance : str
        ``"GLO-30"`` or ``"GLO-90"``.
    latitude : int
        The tile's southern edge, from -90 to 89. The tile ``N12`` covers 12 to 13 degrees north, and ``S01`` covers
        1 degree south to the equator.
    longitude : int
        The tile's western edge, from -180 to 179.

    Returns
    -------
    name : str
        Such as ``Copernicus_DSM_COG_10_N12_00_E099_00_DEM``.
    """
    _, arc_seconds, _ = _check_instance(instance)
    if not (-90 <= latitude <= 89 and -180 <= longitude <= 179):
        raise ValueError(
            f"A tile's corner is a whole degree from -90 to 89 and -180 to 179, not {latitude}, {longitude}"
        )

    northing = f"{'N' if latitude >= 0 else 'S'}{abs(latitude):02d}_00"
    easting = f"{'E' if longitude >= 0 else 'W'}{abs(longitude):03d}_00"
    return f"Copernicus_DSM_COG_{arc_seconds}_{northing}_{easting}_DEM"


def tile_list_source(instance: str) -> DataSource:
    """
    Declare the list of the tiles an instance's bucket holds.

    Parameters
    ----------
    instance : str
        ``"GLO-30"`` or ``"GLO-90"``.

    Returns
    -------
    source : DataSource
        ``tileList.txt``, one tile name per line.
    """
    bucket, _, _ = _check_instance(instance)
    return DataSource(
        url=f"{bucket}/tileList.txt", filename="tileList.txt", license=LICENSE, citation=CITATION, retrieved=RETRIEVED
    )


def tile_source(instance: str, latitude: int, longitude: int) -> DataSource:
    """
    Declare one tile of an instance, a Cloud Optimized GeoTIFF of one degree by one degree.

    Parameters
    ----------
    instance : str
        ``"GLO-30"`` or ``"GLO-90"``.
    latitude, longitude : int
        The tile's south-west corner, as :func:`tile_name` takes it.

    Returns
    -------
    source : DataSource
        The tile's GeoTIFF under the bucket's own name.
    """
    bucket, _, _ = _check_instance(instance)
    name = tile_name(instance, latitude, longitude)
    return DataSource(
        url=f"{bucket}/{name}/{name}.tif",
        filename=f"{name}.tif",
        license=LICENSE,
        citation=CITATION,
        retrieved=RETRIEVED,
    )


def transform_tile_list(text: str) -> frozenset[str]:
    """
    Read the names in a bucket's tile list.

    Parameters
    ----------
    text : str
        ``tileList.txt`` as published, one name per line.

    Returns
    -------
    names : frozenset of str
        The tile names, such as ``Copernicus_DSM_COG_10_N12_00_E099_00_DEM``.
    """
    return frozenset(line.strip() for line in text.splitlines() if line.strip())


def load_dem_tile_list(instance: str, cache_dir: Path, *, force_reload: bool = False) -> frozenset[str]:
    """
    Load the names of every tile an instance has.

    The bucket leaves out tiles that hold no land, and GLO-30 Public also leaves out the tiles of a few countries not
    yet released. Checking a name against this list tells a missing tile from a failed download. The list, under 1
    MB, is downloaded into the instance's folder under ``cache_dir`` on first use.

    Parameters
    ----------
    instance : str
        ``"GLO-30"`` or ``"GLO-90"``.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download the list again. Default False.

    Returns
    -------
    names : frozenset of str
        See :func:`transform_tile_list`.

    Examples
    --------
    Keep the tiles of a box that the bucket has:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.copernicus_dem import load_dem_tile_list, tile_name

        available = load_dem_tile_list("GLO-90", Path("data"))
        corners = [(lat, lon) for lat in range(13, 23) for lon in range(100, 108)]
        land = [corner for corner in corners if tile_name("GLO-90", *corner) in available]
    """
    _, _, folder = _check_instance(instance)
    path = fetch(tile_list_source(instance), cache_dir / folder, force=force_reload)
    return transform_tile_list(path.read_text())


def transform_dem_tile(heights: np.ndarray, transform: Affine) -> xr.DataArray:
    """
    Put one tile's heights on the latitude and longitude of its pixel centers.

    Parameters
    ----------
    heights : ndarray
        The tile's single band, rows from north to south.
    transform : Affine
        The GeoTIFF's transform, whose origin is the corner of the north-west pixel.

    Returns
    -------
    height : DataArray
        Heights in meters above the EGM2008 geoid, as float32 along ``latitude`` (north to south) and ``longitude``.
        The surface includes buildings and trees. The file declares no fill value, so the sea inside a coastal tile
        holds the heights the publisher gave it, near zero.
    """
    rows, columns = heights.shape
    longitude = transform.c + (np.arange(columns) + 0.5) * transform.a
    latitude = transform.f + (np.arange(rows) + 0.5) * transform.e

    return xr.DataArray(
        heights,
        dims=("latitude", "longitude"),
        coords={"latitude": latitude, "longitude": longitude},
        name="height",
        attrs={"units": "m"},
    )


def load_dem_tile(
    instance: str, latitude: int, longitude: int, cache_dir: Path, *, force_reload: bool = False
) -> xr.DataArray:
    """
    Load one tile of the Copernicus digital surface model.

    The tile is downloaded from the instance's open AWS bucket, with no account, into ``copernicus_dem_30/`` or
    ``copernicus_dem_90/`` under ``cache_dir``. A GLO-30 tile is up to about 50 MB on disk and 52 MB in memory below 50
    degrees of latitude, and a GLO-90 tile up to about 6 MB. Tiles narrow in longitude toward the poles. A tile the
    bucket does not have, over the sea or not yet released, is refused before any download, with the tile list
    downloaded once to tell.

    Parameters
    ----------
    instance : str
        ``"GLO-30"`` for 1 arc second (about 30 m), or ``"GLO-90"`` for 3 arc seconds (about 90 m).
    latitude, longitude : int
        The tile's south-west corner, as :func:`tile_name` takes it.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download the tile again. Default False.

    Returns
    -------
    height : DataArray
        See :func:`transform_dem_tile`.

    Examples
    --------
    The GLO-90 tile over Vientiane:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.copernicus_dem import load_dem_tile

        height = load_dem_tile("GLO-90", 17, 102, Path("data"))
    """
    _, _, folder = _check_instance(instance)
    name = tile_name(instance, latitude, longitude)
    if name not in load_dem_tile_list(instance, cache_dir):
        raise ValueError(
            f"{instance} has no tile {name}. The bucket leaves out tiles with no land, whose heights can be taken as "
            "zero, and GLO-30 Public leaves out a few countries; GLO-90 covers those."
        )

    path = fetch(tile_source(instance, latitude, longitude), cache_dir / folder, force=force_reload)
    with rasterio.open(path) as tile:
        return transform_dem_tile(tile.read(1), tile.transform)
