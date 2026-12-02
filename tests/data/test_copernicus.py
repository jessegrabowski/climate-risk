from pathlib import Path

import pytest

from climate_risk.data import copernicus


@pytest.fixture
def data_store(monkeypatch):
    """Answer every Data Store request with the request's year, recording the requests made."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            requests.append(("client", kwargs))

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            if request.get("fail"):
                raise RuntimeError("the request was rejected")
            with open(target, "w") as handle:
                handle.write(request["year"])

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_answer_lands_at_the_target(tmp_path, data_store):
    target = copernicus.retrieve("gtsm", {"year": "2005"}, tmp_path / "gtsm" / "2005.zip")

    assert target.read_text() == "2005"
    assert data_store == [("client", {"quiet": True}), ("gtsm", {"year": "2005"})]


def test_a_present_target_is_not_requested_again(tmp_path, data_store):
    copernicus.retrieve("gtsm", {"year": "2005"}, tmp_path / "2005.zip")
    copernicus.retrieve("gtsm", {"year": "2005"}, tmp_path / "2005.zip")

    assert len(data_store) == 2


def test_force_requests_again(tmp_path, data_store):
    target = tmp_path / "2005.zip"
    target.write_text("stale")

    copernicus.retrieve("gtsm", {"year": "2005"}, target, force=True)

    assert target.read_text() == "2005"


def test_a_dataset_on_another_store_is_requested_from_it(tmp_path, data_store):
    copernicus.retrieve("flood", {"year": "2005"}, tmp_path / "2005.nc", data_store=copernicus.FLOOD_DATA_STORE)

    assert data_store[0] == ("client", {"url": "https://ewds.climate.copernicus.eu/api", "quiet": True})


def test_the_setup_steps_point_to_the_license_page_on_the_store_that_serves_the_dataset(
    tmp_path, data_store, monkeypatch
):
    monkeypatch.delenv("CDSAPI_KEY")
    monkeypatch.setenv("CDSAPI_RC", str(tmp_path / ".cdsapirc"))

    with pytest.raises(
        FileNotFoundError, match=r"ewds\.climate\.copernicus\.eu/datasets/flood\?tab=download"
    ) as raised:
        copernicus.retrieve("flood", {}, tmp_path / "a.nc", data_store=copernicus.FLOOD_DATA_STORE)

    # The key is the Climate Data Store's whichever store serves the dataset, so that is the url the steps write.
    assert "url: https://cds.climate.copernicus.eu/api" in str(raised.value)


def test_a_failed_request_leaves_no_target(tmp_path, data_store):
    """A target that exists is a cache hit, so a failed request must never leave one behind."""
    target = tmp_path / "2005.zip"

    with pytest.raises(RuntimeError, match="rejected"):
        copernicus.retrieve("gtsm", {"year": "2005", "fail": True}, target)

    assert not target.exists()


def test_a_missing_key_raises_with_the_setup_steps_before_any_request(tmp_path, data_store, monkeypatch):
    monkeypatch.delenv("CDSAPI_KEY")
    monkeypatch.setenv("CDSAPI_RC", str(tmp_path / ".cdsapirc"))

    with pytest.raises(FileNotFoundError, match="datasets/gtsm\\?tab=download") as raised:
        copernicus.retrieve("gtsm", {"year": "2005"}, tmp_path / "2005.zip")

    assert str(tmp_path / ".cdsapirc") in str(raised.value)
    assert data_store == []
    assert not (tmp_path / "2005.zip").exists()


def test_a_cached_answer_needs_no_key(tmp_path, data_store, monkeypatch):
    monkeypatch.delenv("CDSAPI_KEY")
    monkeypatch.setenv("CDSAPI_RC", str(tmp_path / ".cdsapirc"))
    target = tmp_path / "2005.zip"
    target.write_text("2005")

    assert copernicus.retrieve("gtsm", {"year": "2005"}, target) == target


@pytest.mark.parametrize("configured_by", ["key in the environment", "rc file naming another store"])
def test_every_request_goes_to_the_climate_data_store(tmp_path, monkeypatch, configured_by):
    """cdsapi takes its url from CDSAPI_URL or the rc file, and raises when neither names one."""
    servers = []

    class ResolvingClient:
        def __init__(self, url=None, key=None, **kwargs):
            self.url, _, _ = copernicus.cdsapi.api.get_url_key_verify(url, key, None)

        def retrieve(self, dataset, request, target):
            servers.append(self.url)
            Path(target).write_text("answer")

    monkeypatch.setattr(copernicus.cdsapi, "Client", ResolvingClient)
    monkeypatch.delenv("CDSAPI_URL", raising=False)
    monkeypatch.delenv("CDSAPI_KEY", raising=False)
    rc_file = tmp_path / ".cdsapirc"
    monkeypatch.setenv("CDSAPI_RC", str(rc_file))
    if configured_by == "key in the environment":
        monkeypatch.setenv("CDSAPI_KEY", "a key")
    else:
        rc_file.write_text("url: https://another-store.example/api\nkey: a key\n")

    copernicus.retrieve("gtsm", {"year": "2005"}, tmp_path / "2005.zip")

    assert servers == [f"{copernicus.DATA_STORE}/api"]
