from pathlib import Path

import pytest

from climate_risk.data import copernicus
from climate_risk.data.copernicus import SourceFailed, cds_area, era5_request, read_key, retrieve

KEY = "FAKE-KEY-FOR-TESTS"


def test_key_is_read_from_the_rc_file(tmp_path: Path):
    rc = tmp_path / ".cdsapirc"
    rc.write_text(f"url: https://example.invalid/api\nkey: {KEY}\n")

    assert read_key(rc) == KEY


def test_a_file_without_a_key_line_is_refused(tmp_path: Path):
    rc = tmp_path / ".cdsapirc"
    rc.write_text("url: https://example.invalid/api\n")

    with pytest.raises(SourceFailed, match="no 'key:' line"):
        read_key(rc)


def test_box_is_turned_into_the_cds_order():
    assert cds_area((80.0, 26.0, 89.0, 31.0)) == [31.0, 80.0, 26.0, 89.0]


def test_request_names_every_month_and_the_box():
    request = era5_request([2000, 2001], (80.0, 26.0, 89.0, 31.0))

    assert request["year"] == ["2000", "2001"]
    assert len(request["month"]) == 12
    assert request["area"] == [31.0, 80.0, 26.0, 89.0]


class FailingClient:
    def __init__(self):
        self.calls = 0

    def retrieve(self, dataset, request, target):
        self.calls += 1
        raise RuntimeError(f"rejected the key {KEY}")


class WritingClient:
    def retrieve(self, dataset, request, target):
        Path(target).write_text("data")


def test_failures_stop_after_two_attempts_and_never_show_the_key(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(copernicus, "read_key", lambda *args: KEY)
    client = FailingClient()

    with pytest.raises(SourceFailed) as caught:
        retrieve(client, "dataset", {}, tmp_path / "out.nc")

    assert client.calls == copernicus.ATTEMPTS
    assert KEY not in str(caught.value)
    assert "<key>" in str(caught.value)


def test_a_finished_download_is_kept_and_not_repeated(tmp_path: Path):
    target = tmp_path / "nested" / "out.nc"

    assert retrieve(WritingClient(), "dataset", {}, target) == target
    assert target.read_text() == "data"
    # The client of the second call would fail, so it must not be used.
    assert retrieve(FailingClient(), "dataset", {}, target) == target
    assert not target.with_suffix(".nc.part").exists()
