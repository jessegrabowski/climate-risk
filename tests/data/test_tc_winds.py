import sys
import types

from typing import Any

import numpy as np
import pytest

from scipy import sparse

from climate_risk.data import tc_winds
from climate_risk.data.tc_winds import KNOTS_34, KNOTS_64, annual_maximum_wind, threshold_fields


class Stamp:
    def __init__(self, year):
        self.dt = types.SimpleNamespace(year=types.SimpleNamespace(values=[year]))


class Track:
    def __init__(self, year, peak):
        self.time = Stamp(year)
        self.peak = np.asarray(peak, dtype=float)


class Centroids:
    def __init__(self, lat, lon):
        self.lat, self.lon = lat, lon


class TCTracks:
    wanted: list = []
    calls: list = []

    def __init__(self, data=None):
        self.data = data

    @classmethod
    def from_ibtracs_netcdf(cls, **kwargs):
        cls.calls.append(kwargs)
        return cls(list(cls.wanted))

    def equal_timestep(self, step):
        assert step == 1.0


class TropCyclone:
    batches: list = []

    @classmethod
    def from_tracks(cls, tracks, **kwargs):
        assert kwargs["model"] == "H08"
        cls.batches.append(len(tracks.data))
        return types.SimpleNamespace(intensity=sparse.csr_matrix(np.vstack([t.peak for t in tracks.data])))


@pytest.fixture
def fake_climada(monkeypatch):
    TCTracks.calls, TropCyclone.batches = [], []
    module: Any = types.ModuleType("climada.hazard")
    module.Centroids, module.TCTracks, module.TropCyclone = Centroids, TCTracks, TropCyclone
    monkeypatch.setitem(sys.modules, "climada", types.ModuleType("climada"))
    monkeypatch.setitem(sys.modules, "climada.hazard", module)


def test_importing_the_module_needs_no_climada():
    assert "climada" not in tc_winds.__dict__


def test_the_year_takes_the_strongest_wind_of_its_own_storms_only(fake_climada, tmp_path):
    TCTracks.wanted = [
        Track(2000, [10, 0, 5]),
        Track(2000, [20, 3, 0]),
        Track(1999, [99, 99, 99]),  # began the year before, within the requested range
        Track(2001, [99, 99, 99]),
    ]

    wind, storms = annual_maximum_wind(tmp_path / "ibtracs.nc", 2000, np.array([0, 1, 2.0]), np.array([0, 0, 0.0]))

    assert storms == 2
    assert wind.tolist() == [20.0, 3.0, 5.0]
    assert wind.dtype == np.float32
    assert TCTracks.calls[0]["year_range"] == (1999, 2001)


def test_storms_go_to_climada_in_batches(fake_climada, tmp_path):
    TCTracks.wanted = [Track(2000, [1.0]) for _ in range(5)]

    annual_maximum_wind(tmp_path / "ibtracs.nc", 2000, np.array([0.0]), np.array([0.0]), batch=2)

    assert TropCyclone.batches == [2, 2, 1]


def test_a_year_without_storms_is_all_zero(fake_climada, tmp_path):
    TCTracks.wanted = []

    wind, storms = annual_maximum_wind(tmp_path / "ibtracs.nc", 2000, np.array([0.0, 1.0]), np.array([0.0, 0.0]))

    assert storms == 0
    assert wind.tolist() == [0.0, 0.0]


def test_threshold_flags_include_the_limit_itself():
    wind = np.array([0.0, KNOTS_34, 30.0, KNOTS_64])

    fields = threshold_fields(wind, {"tc_over_34kt": KNOTS_34, "tc_over_64kt": KNOTS_64})

    assert fields["tc_over_34kt"].tolist() == [0.0, 1.0, 1.0, 1.0]
    assert fields["tc_over_64kt"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert fields["tc_wind"].tolist() == wind.tolist()
