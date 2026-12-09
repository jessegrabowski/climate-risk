import io
import zipfile

from collections.abc import Mapping
from pathlib import Path

import polars as pl

from climate_risk.data.cache import builder_fingerprint, cached, polars_parquet
from climate_risk.data.source import ManualSource

# The archive is served only to users signed in to NASA Earthdata, so it is placed by hand. Its terms allow
# redistribution; the login is the only reason it is not fetched.
LECZ = ManualSource(
    filename="lecz-urban-rural-population-land-area-estimates-v3-xlsm.zip",
    homepage="https://www.earthdata.nasa.gov/data/catalog/sedac-ciesin-sedac-lecz-urplaev3-3.00",
    license="CC BY 4.0. Downloading needs a free NASA Earthdata login.",
    citation=(
        "Center for International Earth Science Information Network (CIESIN), Columbia University, and CUNY Institute "
        "for Demographic Research (CIDR), City University of New York. 2021. Low Elevation Coastal Zone (LECZ) "
        "Urban-Rural Population and Land Area Estimates, Version 3. Palisades, NY: NASA Socioeconomic Data and "
        "Applications Center (SEDAC). https://doi.org/10.7927/d1x1-d702. Method: MacManus, K., Balk, D., Engin, H., "
        "McGranahan, G., and Inman, R. (2021). Earth Syst. Sci. Data, 13, 5747-5801, "
        "https://doi.org/10.5194/essd-13-5747-2021"
    ),
    retrieved="2026-12-09",
    sha256="53d336b0ea8a4a650c998845d6db28d30533ce357391d4bcacef01533245a6d8",
)

FOLDER = "lecz"
WORKBOOK = "lecz_v3/data/lecz-v3.xlsm"

# The workbook's long-format sheets of population counts, one per population source, and of land area. Its sheets of
# built-up area and mean administrative unit area, and its wide summary sheet, are not read.
SHEETS = ("ghspop", "gpw411", "landscan", "worldpop", "landarea")


def transform_lecz(sheets: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    """
    Stack the workbook's population and land area sheets, which share one layout.

    Parameters
    ----------
    sheets : mapping of str to DataFrame
        The sheets named in ``SHEETS``, as read from ``lecz-v3.xlsm``.

    Returns
    -------
    estimates : DataFrame
        One row per country, elevation source, LECZ band, urban concept and class, measure and year, under the
        workbook's own column names. ``variable`` names the measure: ``ghspop``, ``gpw411``, ``landscan`` and
        ``worldpop`` are population counts from those sources, and ``gpw411-landareakm`` is land area in square
        kilometers. ``LECZCODE`` is 5 for 0 to 5 m, 10 for 6 to 10 m and 11 for land higher or not contiguous to
        the coast, as ``LECZDESCRIPTION`` spells out. ``LECZSOURCE`` is the elevation model, such as ``MERIT DEM``.
        ``URSOURCE`` is the urban classification that splits each band into classes, and ``ELEVATION`` is the band
        unsplit, so each classification repeats the same band totals. ``year`` is an integer: 1990, 2000 or 2015, and only 2000 and 2015 for LandScan and
        WorldPop.
    """
    return pl.concat([sheets[name] for name in SHEETS], how="vertical_relaxed").with_columns(
        pl.col("year").cast(pl.Int64), pl.col("value").cast(pl.Float64)
    )


def load_lecz(cache_dir: Path) -> pl.DataFrame:
    """
    Load CIESIN's Low Elevation Coastal Zone population and land area estimates, version 3.

    The archive must be placed by hand at ``lecz/lecz-urban-rural-population-land-area-estimates-v3-xlsm.zip`` under
    ``cache_dir``, after signing in to NASA Earthdata at the declaration's ``homepage``. It is about 77 MB, and must be
    the release the declaration's ``sha256`` names. The frame read from it is cached beside it.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.

    Returns
    -------
    estimates : DataFrame
        See :func:`transform_lecz`.

    Examples
    --------
    The people in each country's 0 to 10 m zone in 2015 on the MERIT elevation model and the GHS population grid,
    with the bands unsplit by urban class:

    .. code-block:: python

        from pathlib import Path

        import polars as pl

        from climate_risk.data.lecz import load_lecz

        estimates = load_lecz(Path("data"))
        zone = (
            estimates.filter(
                pl.col("variable") == "ghspop",
                pl.col("LECZSOURCE") == "MERIT DEM",
                pl.col("URSOURCE") == "ELEVATION",
                pl.col("LECZCODE").is_in([5, 10]),
                pl.col("year") == 2015,
            )
            .group_by("ISO3")
            .agg(pl.col("value").sum())
        )
    """
    archive = LECZ.require(cache_dir / FOLDER)

    def build() -> pl.DataFrame:
        with zipfile.ZipFile(archive) as members:
            workbook = members.read(WORKBOOK)
        return transform_lecz({name: pl.read_excel(io.BytesIO(workbook), sheet_name=name) for name in SHEETS})

    reading = builder_fingerprint(build, transform_lecz, LECZ, WORKBOOK, SHEETS)

    return cached(cache_dir, "lecz", build, polars_parquet(), params={"reading": reading})
