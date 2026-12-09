import json
import re
import zipfile

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
import xarray as xr

from rasterio.windows import Window, from_bounds

from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

# Each event is a zip of the GeoTIFF, its properties, the README and the license, in the bucket the publisher's
# repository names. The bucket gfd_v3 holds the same GeoTIFFs unzipped, without the license.
BUCKET = "https://storage.googleapis.com/gfd_v1_4"
LISTING_URL = (
    "https://storage.googleapis.com/storage/v1/b/gfd_v1_4/o?fields=items(name,size),nextPageToken&maxResults=5000"
)
FOLDER = "global_flood_database"
LICENSE = "CC BY-NC 4.0, noncommercial use only; the full text is LICENSE.txt in every event's zip"
CITATION = (
    "Tellman, B., J. A. Sullivan, C. Kuhn, A. J. Kettner, C. S. Doyle, G. R. Brakenridge, T. A. Erickson and "
    "D. A. Slayback (2021). Satellite imaging reveals increased proportion of population exposed to floods. "
    "Nature, 596, 80-86. https://doi.org/10.1038/s41586-021-03695-w"
)
RETRIEVED = "2026-12-09"

LISTING = DataSource(
    url=LISTING_URL, filename="gfd_v1_4_listing.json", license=LICENSE, citation=CITATION, retrieved=RETRIEVED
)
EVENT_NAME = re.compile(r"DFO_(\d+)_From_(\d{8})_to_(\d{8})\.zip")
BANDS = ("flooded", "duration", "clear_views", "clear_perc", "jrc_perm_water")


def transform_gfd_listing(text: str) -> pl.DataFrame:
    """
    Read the events from a listing of the bucket.

    Parameters
    ----------
    text : str
        The Cloud Storage JSON listing of ``gfd_v1_4``, with each object's ``name`` and ``size``.

    Returns
    -------
    events : DataFrame
        One row per event: ``id``, the Dartmouth Flood Observatory event number; ``began`` and ``ended``, the dates
        of the composite; ``name``, the zip in the bucket; and ``size`` in bytes. Sorted by ``id``.
    """
    listing = json.loads(text)
    if "nextPageToken" in listing:
        raise ValueError("The bucket listing is cut short, so events past the first page are missing")

    rows = []
    for item in listing.get("items", []):
        match = EVENT_NAME.fullmatch(item["name"])
        if match is None:
            continue
        number, began, ended = match.groups()
        rows.append(
            {
                "id": int(number),
                "began": date.fromisoformat(f"{began[:4]}-{began[4:6]}-{began[6:]}"),
                "ended": date.fromisoformat(f"{ended[:4]}-{ended[4:6]}-{ended[6:]}"),
                "name": item["name"],
                "size": int(item["size"]),
            }
        )
    schema = {"id": pl.Int64, "began": pl.Date, "ended": pl.Date, "name": pl.String, "size": pl.Int64}
    return pl.DataFrame(rows, schema=schema).sort("id")


def load_gfd_events(cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load the list of the flood events the Global Flood Database maps.

    The bucket's listing, about 0.1 MB, is downloaded into ``global_flood_database/`` under ``cache_dir`` on first
    use.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download the listing again. Default False.

    Returns
    -------
    events : DataFrame
        See :func:`transform_gfd_listing`.

    Examples
    --------
    The events that began in 2011:

    .. code-block:: python

        from datetime import date
        from pathlib import Path

        import polars as pl

        from climate_risk.data.global_flood_database import load_gfd_events

        events = load_gfd_events(Path("data"))
        in_2011 = events.filter(pl.col("began").is_between(date(2011, 1, 1), date(2011, 12, 31)))
    """
    path = fetch(LISTING, cache_dir / FOLDER, force=force_reload)
    return transform_gfd_listing(path.read_text())


def gfd_event_source(name: str) -> DataSource:
    """
    Declare one event's zip.

    Parameters
    ----------
    name : str
        The zip's name in the bucket, the ``name`` column of :func:`load_gfd_events`.

    Returns
    -------
    source : DataSource
        The zip, holding the GeoTIFF, the event's properties, the README and the license.
    """
    if EVENT_NAME.fullmatch(name) is None:
        raise ValueError(f"An event is named like DFO_1614_From_20000711_to_20000810.zip, not {name!r}")
    return DataSource(url=f"{BUCKET}/{name}", filename=name, license=LICENSE, citation=CITATION, retrieved=RETRIEVED)


def transform_gfd_event(bands: np.ndarray, transform: rasterio.Affine, properties: dict[str, object]) -> xr.Dataset:
    """
    Name the bands of an event's GeoTIFF and place them on latitude and longitude.

    Parameters
    ----------
    bands : ndarray
        The GeoTIFF's five bands, in the file's order, rows from north to south.
    transform : Affine
        The transform of the area read, whose origin is the corner of its north-west pixel.
    properties : dict
        The event's ``DFO_<id>_properties.json``.

    Returns
    -------
    event : Dataset
        The bands under the publisher's names, as float32 along ``latitude`` (north to south) and ``longitude``, on
        the MODIS grid of about 250 m. ``flooded`` is 1 where water was mapped during the event and 0 where it was not;
        ``duration`` counts the days flooded; ``clear_views`` counts the cloud-free observations; ``clear_perc`` is
        the share of the event's days that were cloud-free, 0 to 1; ``jrc_perm_water`` is 1 on permanent water. Pixels
        outside the event's area are NaN. The properties, such as ``dfo_dead`` and ``dfo_main_cause``, are attributes.
    """
    if bands.shape[0] != len(BANDS):
        raise ValueError(f"An event has the bands {', '.join(BANDS)}, but this one has {bands.shape[0]}")

    _, rows, columns = bands.shape
    longitude = transform.c + (np.arange(columns) + 0.5) * transform.a
    latitude = transform.f + (np.arange(rows) + 0.5) * transform.e

    return xr.Dataset(
        {name: (("latitude", "longitude"), band) for name, band in zip(BANDS, bands, strict=True)},
        coords={"latitude": latitude, "longitude": longitude},
        attrs=dict(properties),
    )


def load_gfd_event(
    event_id: int,
    cache_dir: Path,
    *,
    bounds: tuple[float, float, float, float] | None = None,
    force_reload: bool = False,
) -> xr.Dataset:
    """
    Load the flood map of one event in the Global Flood Database, mapped from MODIS at about 250 m.

    The event's zip, 0.5 to 180 MB, is downloaded into ``global_flood_database/`` under ``cache_dir`` on first use. An
    event covers the area the Dartmouth Flood Observatory gave it, often several countries, and is read from the zip
    in full unless ``bounds`` limits it. An event of 15 MB takes 1.4 GB in memory, and the largest several times
    that. An id the bucket does not have is refused before the event is downloaded, with the bucket's listing
    downloaded once to tell. The license is noncommercial.

    Parameters
    ----------
    event_id : int
        The Dartmouth Flood Observatory event number, the ``id`` column of :func:`load_gfd_events`.
    cache_dir : Path
        Directory the source caches live under.
    bounds : tuple of float, optional
        West, south, east and north, in degrees, to read only that part of the event. Default None, all of it.
    force_reload : bool, optional
        Download the event again. Default False.

    Returns
    -------
    event : Dataset
        See :func:`transform_gfd_event`.

    Examples
    --------
    The area flooded around Vientiane in the Mekong flood of July 2000:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.global_flood_database import load_gfd_event

        event = load_gfd_event(1614, Path("data"), bounds=(102.0, 17.5, 103.0, 18.5))
        flooded = event["flooded"] == 1
    """
    events = load_gfd_events(cache_dir).filter(pl.col("id") == event_id)
    if events.is_empty():
        raise ValueError(f"The Global Flood Database has no event {event_id}")

    name = events["name"].item()
    path = fetch(gfd_event_source(name), cache_dir / FOLDER, force=force_reload)
    stem = name.removesuffix(".zip")

    with zipfile.ZipFile(path) as archive:
        properties = json.loads(archive.read(f"DFO_{event_id}_properties.json"))

    with rasterio.open(f"zip://{path}!{stem}.tif") as image:
        if bounds is None:
            window = Window(0, 0, image.width, image.height)
        else:
            window = from_bounds(*bounds, transform=image.transform).round_offsets().round_lengths()
            window = window.intersection(Window(0, 0, image.width, image.height))
        return transform_gfd_event(image.read(window=window), image.window_transform(window), properties)
