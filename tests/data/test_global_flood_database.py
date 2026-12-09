import io
import json
import zipfile

from datetime import date

import numpy as np
import pytest
import rasterio

from rasterio.transform import from_origin

from climate_risk.data.global_flood_database import (
    BANDS,
    BUCKET,
    FOLDER,
    LISTING,
    gfd_event_source,
    load_gfd_event,
    load_gfd_events,
    transform_gfd_event,
    transform_gfd_listing,
)

NAME = "DFO_1614_From_20000711_to_20000810.zip"
PROPERTIES = {"id": 1614, "dfo_dead": 33, "dfo_main_cause": "Monsoonal rain"}
ORIGIN = from_origin(102.0, 18.0, 0.25, 0.25)


def listing_text(*, cut_short: bool = False) -> str:
    """The bucket's JSON listing: one event, and one object that is not an event."""
    listing: dict[str, object] = {
        "items": [{"name": NAME, "size": "15939737"}, {"name": "README.txt", "size": "10"}],
    }
    if cut_short:
        listing["nextPageToken"] = "next"
    return json.dumps(listing)


def bands() -> np.ndarray:
    """Five bands of four rows by four columns, the first with NaN outside the event's area."""
    values = np.zeros((5, 4, 4), dtype="float32")
    values[0] = [[1, 0, 0, np.nan], [1, 1, 0, np.nan], [0, 0, 0, np.nan], [0, 0, 0, np.nan]]
    values[1] = 3
    return values


def event_zip() -> bytes:
    """An event's zip as the bucket lays it out: the GeoTIFF, the properties, the README and the license."""
    image = io.BytesIO()
    profile = {
        "driver": "GTiff",
        "width": 4,
        "height": 4,
        "count": 5,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": ORIGIN,
    }
    with rasterio.MemoryFile() as memory:
        with memory.open(**profile) as target:
            target.write(bands())
        image.write(memory.read())

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(NAME.replace(".zip", ".tif"), image.getvalue())
        archive.writestr("DFO_1614_properties.json", json.dumps(PROPERTIES))
        archive.writestr("README_GFD.pdf", b"%PDF")
        archive.writestr("LICENSE.txt", "Creative Commons Attribution-NonCommercial 4.0")
    return buffer.getvalue()


def test_the_listing_gives_each_event_its_number_and_dates():
    events = transform_gfd_listing(listing_text())

    assert events.to_dicts() == [
        {"id": 1614, "began": date(2000, 7, 11), "ended": date(2000, 8, 10), "name": NAME, "size": 15939737}
    ]


def test_a_listing_cut_short_is_refused():
    with pytest.raises(ValueError, match="cut short"):
        transform_gfd_listing(listing_text(cut_short=True))


def test_an_event_is_declared_at_its_name_in_the_bucket():
    source = gfd_event_source(NAME)

    assert source.url == f"{BUCKET}/{NAME}"
    assert "noncommercial" in source.license

    with pytest.raises(ValueError, match="DFO_1614"):
        gfd_event_source("../secret.zip")


def test_the_bands_are_named_and_placed_on_pixel_centers():
    event = transform_gfd_event(bands(), ORIGIN, PROPERTIES)

    assert list(event.data_vars) == list(BANDS)
    assert event["latitude"].to_numpy().tolist() == [17.875, 17.625, 17.375, 17.125]
    assert event["longitude"].to_numpy().tolist() == [102.125, 102.375, 102.625, 102.875]
    assert int(event["flooded"].sum()) == 3
    assert np.isnan(event["flooded"].sel(longitude=102.875).to_numpy()).all()
    assert event.attrs["dfo_dead"] == 33


def test_a_file_with_other_bands_is_refused():
    with pytest.raises(ValueError, match="flooded, duration"):
        transform_gfd_event(bands()[:3], ORIGIN, PROPERTIES)


def test_an_event_is_downloaded_once_and_read_whole_or_in_part(tmp_path, serve_downloads):
    requested = serve_downloads({LISTING.url: listing_text().encode(), f"{BUCKET}/{NAME}": event_zip()})

    whole = load_gfd_event(1614, tmp_path)
    part = load_gfd_event(1614, tmp_path, bounds=(102.0, 17.5, 102.5, 18.0))

    assert sorted(requested) == sorted([LISTING.url, f"{BUCKET}/{NAME}"])
    assert (tmp_path / FOLDER / NAME).exists()
    assert whole.sizes == {"latitude": 4, "longitude": 4}
    assert whole.attrs["dfo_main_cause"] == "Monsoonal rain"
    assert part["flooded"].to_numpy().tolist() == [[1.0, 0.0], [1.0, 1.0]]
    assert part["latitude"].to_numpy().tolist() == [17.875, 17.625]


def test_an_event_the_bucket_does_not_have_is_refused_before_it_is_downloaded(tmp_path, serve_downloads):
    requested = serve_downloads({LISTING.url: listing_text().encode()})

    with pytest.raises(ValueError, match="no event 9999"):
        load_gfd_event(9999, tmp_path)

    assert requested == [LISTING.url]
    assert load_gfd_events(tmp_path)["id"].to_list() == [1614]
