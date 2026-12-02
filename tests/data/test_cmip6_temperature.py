import pytest
import xarray as xr

from climate_risk.data.cmip6_temperature import load_cmip6_temperature, transform_cmip6_temperature
from tests.data.test_cmip6_monthly import data_store  # noqa: F401


def test_the_temperature_is_in_degrees_celsius():
    field = xr.DataArray([273.15, 300.15], dims="time")

    temperature = transform_cmip6_temperature(field)

    assert temperature.to_numpy().tolist() == pytest.approx([0.0, 27.0])
    assert temperature.attrs["units"] == "degC"
    assert temperature.name == "temperature"
    assert temperature.dtype == "float32"


def test_the_loader_asks_for_the_temperature_variable_and_returns_months_in_degrees(tmp_path, data_store):  # noqa: F811
    temperature = load_cmip6_temperature("access_cm2", "historical", [2005, 2006], tmp_path)

    assert data_store[0][1]["variable"] == "near_surface_air_temperature"
    assert temperature.sizes["time"] == 24
    assert temperature.isel(time=0, latitude=0, longitude=0).item() == pytest.approx(-273.15)
