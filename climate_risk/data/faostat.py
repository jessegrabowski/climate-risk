import io
import zipfile

from pathlib import Path

import polars as pl

from climate_risk.data.cache import builder_fingerprint, cached, polars_parquet
from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

FAOSTAT_BULK = "https://bulks-faostat.fao.org/production"

# One zip per domain, so the domains get a directory of their own.
FOLDER = "faostat"

# Each domain the loader serves: the stem of its bulk file, the domain's name on FAOSTAT and the year it was last
# updated, which the citation FAO asks for carries.
DOMAINS = {
    "value_of_production": ("Value_of_Production", "Value of Agricultural Production", 2026),
    "production": ("Production_Crops_Livestock", "Crops and livestock products", 2025),
    "prices": ("Prices", "Producer Prices", 2026),
}

# Columns the files hold as numbers. Every other column is text, and the two holding international codes carry a
# leading apostrophe.
INTEGER_COLUMNS = ("Area Code", "Item Code", "Element Code", "Year Code", "Year", "Months Code")
QUOTED_CODE_COLUMNS = ("Area Code (M49)", "Item Code (CPC)")


def faostat_source(domain: str) -> DataSource:
    """
    Declare the bulk download of one FAOSTAT domain, all areas and years in the normalized layout.

    Parameters
    ----------
    domain : str
        One of the keys of ``DOMAINS``.

    Returns
    -------
    source : DataSource
        The domain's zip, holding the data and its code lists as CSV files.
    """
    if domain not in DOMAINS:
        raise ValueError(f"The domain is one of {', '.join(DOMAINS)}, not {domain!r}")

    stem, title, updated = DOMAINS[domain]
    filename = f"{stem}_E_All_Data_(Normalized).zip"

    return DataSource(
        url=f"{FAOSTAT_BULK}/{filename}",
        filename=filename,
        license="CC BY 4.0 (FAO Statistical Database Terms of Use), https://www.fao.org/contact-us/terms/db-terms-of-use",
        citation=(
            f"FAO. {updated}. FAOSTAT: {title}. Accessed on 9 December 2026. https://www.fao.org/faostat/en/#data. "
            "Licence: CC-BY-4.0."
        ),
        retrieved="2026-12-09",
    )


def transform_faostat(raw: pl.DataFrame) -> pl.DataFrame:
    """
    Type the columns of a domain's normalized CSV, read as text.

    Parameters
    ----------
    raw : DataFrame
        The ``*_E_All_Data_(Normalized).csv`` member of a bulk zip, every column read as a string.

    Returns
    -------
    records : DataFrame
        One row per area, item, element and year, and per month for prices, under the file's own column names. The
        codes and ``Year`` are integers and ``Value`` a float in the row's ``Unit``. ``Area Code (M49)`` and ``Item
        Code (CPC)`` stay text without the apostrophe the file prefixes them with. ``Area`` includes FAO's regional
        and income aggregates as well as countries. ``Flag`` says how FAO obtained the value, as listed in the zip's
        flags file.
    """
    return raw.with_columns(
        *(pl.col(column).cast(pl.Int64) for column in INTEGER_COLUMNS if column in raw.columns),
        *(pl.col(column).str.strip_prefix("'") for column in QUOTED_CODE_COLUMNS),
        pl.col("Value").cast(pl.Float64),
    )


def load_faostat(domain: str, cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load every area, item and year of one FAOSTAT domain.

    The domain's bulk zip is downloaded from FAO into ``faostat/`` under ``cache_dir`` on first use, and the frame read
    from it is cached beside it. The zips are 12 MB for prices, 30 MB for the value of production and 34 MB for
    production, and their CSV files 0.2 to 0.6 GB.

    Parameters
    ----------
    domain : str
        ``"value_of_production"``, ``"production"`` or ``"prices"``.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache rather than reading it. Default False.

    Returns
    -------
    records : DataFrame
        See :func:`transform_faostat`.

    Examples
    --------
    Load the value of production and keep Morocco's agriculture total in thousands of constant 2014-2016 US dollars:

    .. code-block:: python

        from pathlib import Path

        import polars as pl

        from climate_risk.data.faostat import load_faostat

        value = load_faostat("value_of_production", Path("data"))
        morocco = value.filter(
            pl.col("Area") == "Morocco", pl.col("Item") == "Agriculture", pl.col("Element Code") == 58
        )
    """
    source = faostat_source(domain)
    member = source.filename.removesuffix(".zip") + ".csv"

    def build() -> pl.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        archive = fetch(source, cache_dir / FOLDER, force=force_reload)
        with zipfile.ZipFile(archive) as members:
            raw = pl.read_csv(io.BytesIO(members.read(member)), infer_schema=False, encoding="utf8-lossy")
        return transform_faostat(raw)

    reading = builder_fingerprint(build, transform_faostat, source, INTEGER_COLUMNS, QUOTED_CODE_COLUMNS)

    return cached(
        cache_dir, f"faostat_{domain}", build, polars_parquet(), params={"reading": reading}, force=force_reload
    )
