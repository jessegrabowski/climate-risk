import io

import numpy as np
import pytest
import rasterio

from rasterio.transform import Affine

from climate_risk.data.copernicus_dem import (
    load_dem_tile,
    load_dem_tile_list,
    tile_list_source,
    tile_name,
    tile_source,
    transform_dem_tile,
    transform_tile_list,
)

# Four pixels a side over the tile N12 E099, laid out as the bucket's GLO-30 tiles are: the origin half a pixel
# north-west of the first center, so the centers fall on whole fractions of the degree.
STEP = 0.25
TRANSFORM = Affine(STEP, 0.0, 99.0 - STEP / 2, 0.0, -STEP, 13.0 + STEP / 2)
HEIGHTS = np.arange(16, dtype="float32").reshape(4, 4) - 1.5

LIST = "Copernicus_DSM_COG_10_N12_00_E099_00_DEM\nCopernicus_DSM_COG_10_S01_00_W080_00_DEM\n"


def tile_bytes(heights=HEIGHTS, transform=TRANSFORM) -> bytes:
    """A tile as published: one float32 band, deflate, no fill value, tagged as point samples."""
    buffer = io.BytesIO()
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": heights.shape[1],
        "height": heights.shape[0],
        "count": 1,
        "crs": "EPSG:4326",
        "transform": transform,
        "compress": "deflate",
    }
    with rasterio.MemoryFile() as memory:
        with memory.open(**profile) as tile:
            tile.write(heights, 1)
            tile.update_tags(AREA_OR_POINT="Point")
        buffer.write(memory.read())
    return buffer.getvalue()


def test_tiles_are_named_by_their_south_west_corner_and_resolution():
    assert tile_name("GLO-30", 12, 99) == "Copernicus_DSM_COG_10_N12_00_E099_00_DEM"
    assert tile_name("GLO-90", -1, -80) == "Copernicus_DSM_COG_30_S01_00_W080_00_DEM"


def test_a_tile_is_declared_in_its_folder_of_the_bucket():
    source = tile_source("GLO-90", 17, 102)

    assert source.url == (
        "https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_N17_00_E102_00_DEM/"
        "Copernicus_DSM_COG_30_N17_00_E102_00_DEM.tif"
    )
    assert source.filename == "Copernicus_DSM_COG_30_N17_00_E102_00_DEM.tif"
    assert "Airbus Defence and Space" in source.license


def test_an_unknown_instance_or_corner_is_refused():
    with pytest.raises(ValueError, match="GLO-30, GLO-90"):
        tile_name("GLO-10", 12, 99)
    with pytest.raises(ValueError, match="-90 to 89"):
        tile_name("GLO-30", 90, 99)
    with pytest.raises(ValueError, match="-180 to 179"):
        tile_name("GLO-30", 12, 180)


def test_the_tile_list_is_read_one_name_per_line():
    assert transform_tile_list(LIST) == {
        "Copernicus_DSM_COG_10_N12_00_E099_00_DEM",
        "Copernicus_DSM_COG_10_S01_00_W080_00_DEM",
    }


def test_heights_sit_on_their_pixel_centers_from_north_to_south():
    height = transform_dem_tile(HEIGHTS, TRANSFORM)

    assert height.dims == ("latitude", "longitude")
    assert height["latitude"].to_numpy().tolist() == [13.0, 12.75, 12.5, 12.25]
    assert height["longitude"].to_numpy().tolist() == [99.0, 99.25, 99.5, 99.75]
    assert height.sel(latitude=13.0, longitude=99.0).item() == -1.5
    assert height.attrs["units"] == "m"


def test_a_tile_is_downloaded_once_and_read_back(tmp_path, serve_downloads):
    source = tile_source("GLO-30", 12, 99)
    requested = serve_downloads({tile_list_source("GLO-30").url: LIST.encode(), source.url: tile_bytes()})

    first = load_dem_tile("GLO-30", 12, 99, tmp_path)
    second = load_dem_tile("GLO-30", 12, 99, tmp_path)

    assert (tmp_path / "copernicus_dem_30" / source.filename).exists()
    assert requested == [tile_list_source("GLO-30").url, source.url]
    np.testing.assert_array_equal(first.to_numpy(), HEIGHTS)
    assert first.equals(second)


def test_a_tile_the_bucket_lacks_is_refused_before_its_download(tmp_path, serve_downloads):
    """N13 E099 is over land but absent from this list, as an ocean tile is absent from the real one."""
    requested = serve_downloads({tile_list_source("GLO-30").url: LIST.encode()})

    with pytest.raises(ValueError, match="no tile Copernicus_DSM_COG_10_N13_00_E099_00_DEM"):
        load_dem_tile("GLO-30", 13, 99, tmp_path)

    assert requested == [tile_list_source("GLO-30").url]


def test_each_instance_keeps_its_own_tile_list(tmp_path, serve_downloads):
    serve_downloads({tile_list_source("GLO-30").url: LIST.encode(), tile_list_source("GLO-90").url: b""})

    assert load_dem_tile_list("GLO-30", tmp_path) == transform_tile_list(LIST)
    assert load_dem_tile_list("GLO-90", tmp_path) == frozenset()
