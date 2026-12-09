import io
import zipfile

import polars as pl
import pytest

from climate_risk.data.faostat import DOMAINS, FOLDER, faostat_source, load_faostat, transform_faostat

HEADER = (
    "Area Code,Area Code (M49),Area,Item Code,Item Code (CPC),Item,Element Code,Element,Year Code,Year,Unit,Value,Flag"
)

ROWS = [
    '"143","\'504","Morocco","2051","\'F1232","Agriculture","152",'
    '"Gross Production Value (constant 2014-2016 thousand I$)","2022","2022","1000 Int$","9873517.000000","E"',
    '"143","\'504","Morocco","2051","\'F1232","Agriculture","152",'
    '"Gross Production Value (constant 2014-2016 thousand I$)","2023","2023","1000 Int$","10404221.500000","E"',
]


def normalized_csv(rows=ROWS) -> bytes:
    """The data member of a bulk zip: every field quoted, the M49 and CPC codes behind an apostrophe, CRLF lines."""
    return ("\r\n".join([HEADER, *rows]) + "\r\n").encode()


def bulk_zip(domain: str, rows=ROWS) -> bytes:
    """A bulk zip as FAO publishes it: the normalized data beside the code lists."""
    stem = DOMAINS[domain][0]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"{stem}_E_All_Data_(Normalized).csv", normalized_csv(rows))
        archive.writestr(f"{stem}_E_Flags.csv", b'Flag,Flags\r\n"E","Estimated value"\r\n')
    return buffer.getvalue()


def test_each_domain_is_declared_at_its_bulk_file():
    source = faostat_source("value_of_production")

    assert source.url == ("https://bulks-faostat.fao.org/production/Value_of_Production_E_All_Data_(Normalized).zip")
    assert source.filename == "Value_of_Production_E_All_Data_(Normalized).zip"
    assert "Value of Agricultural Production" in source.citation


def test_an_unknown_domain_is_refused():
    with pytest.raises(ValueError, match="value_of_production, production, prices"):
        faostat_source("trade")


def test_the_columns_keep_their_names_and_values_and_are_typed():
    raw = pl.read_csv(io.BytesIO(normalized_csv()), infer_schema=False)

    records = transform_faostat(raw)

    assert records.columns == HEADER.split(",")
    assert records["Value"].to_list() == [9873517.0, 10404221.5]
    assert records["Year"].to_list() == [2022, 2023]
    assert records.schema["Area Code"] == pl.Int64
    assert records["Unit"].to_list() == ["1000 Int$"] * 2


def test_the_apostrophe_before_the_international_codes_is_dropped():
    """The files write M49 504 as '504 and CPC F1232 as 'F1232, so the codes keep their leading zeros as text."""
    raw = pl.read_csv(io.BytesIO(normalized_csv()), infer_schema=False)

    records = transform_faostat(raw)

    assert records["Area Code (M49)"].to_list() == ["504", "504"]
    assert records["Item Code (CPC)"].to_list() == ["F1232", "F1232"]


def test_prices_keep_their_month_columns():
    header = HEADER.replace("Year,Unit", "Year,Months Code,Months,Unit")
    row = '"143","\'504","Morocco","15","\'0111","Wheat","5532","Producer Price (USD/tonne)","2023","2023","7021","Annual value","USD","412.300000","A"'
    raw = pl.read_csv(io.BytesIO(f"{header}\r\n{row}\r\n".encode()), infer_schema=False)

    records = transform_faostat(raw)

    assert records["Months Code"].to_list() == [7021]
    assert records["Months"].to_list() == ["Annual value"]
    assert records["Value"].to_list() == [412.3]


def test_a_domain_is_downloaded_once_into_its_folder_and_then_read_from_the_cache(tmp_path, serve_downloads):
    source = faostat_source("value_of_production")
    requested = serve_downloads({source.url: bulk_zip("value_of_production")})

    first = load_faostat("value_of_production", tmp_path)
    second = load_faostat("value_of_production", tmp_path)

    assert (tmp_path / FOLDER / source.filename).exists()
    assert requested == [source.url]
    assert first["Value"].to_list() == [9873517.0, 10404221.5]
    assert first.equals(second)


def test_force_reload_downloads_the_domain_again(tmp_path, serve_downloads):
    source = faostat_source("prices")
    requested = serve_downloads({source.url: bulk_zip("prices")})

    load_faostat("prices", tmp_path)
    load_faostat("prices", tmp_path, force_reload=True)

    assert requested == [source.url, source.url]
