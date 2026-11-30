import numpy as np

from scipy.stats import gamma

from climate_risk.data import drought_stats as ds


def test_rolling_sum_needs_a_full_window() -> None:
    total = ds.rolling_sum(np.arange(1.0, 6.0), 3)

    assert np.isnan(total[:2]).all()
    np.testing.assert_allclose(total[2:], [6.0, 9.0, 12.0])


def test_spi_of_gamma_rain_is_close_to_standard_normal_and_ordered() -> None:
    rain = gamma.rvs(2.0, scale=30.0, size=(12 * 200, 2), random_state=np.random.default_rng(0))

    index = ds.spi(rain, 1)

    assert abs(np.nanmean(index)) < 0.05
    assert abs(np.nanstd(index) - 1.0) < 0.05
    januaries = rain[0::12, 0]
    assert index[0::12, 0][januaries.argmin()] == index[0::12, 0].min()


def test_spi_is_missing_where_it_almost_never_rains() -> None:
    rain = np.zeros((12 * 20, 1))
    rain[:24] = 5.0

    assert np.isnan(ds.spi(rain, 1)).all()


def test_monthly_anomaly_removes_the_season() -> None:
    season = np.tile(np.arange(12.0), 3)
    values = season + np.repeat([-1.0, 0.0, 1.0], 12)

    anomaly = ds.monthly_anomaly(values)

    np.testing.assert_allclose(anomaly, np.repeat([-1.0, 0.0, 1.0], 12))


def test_yearly_minimum_is_missing_if_a_month_is() -> None:
    index = np.arange(24.0)
    index[13] = np.nan

    lowest = ds.yearly_minimum(index)

    assert lowest[0] == 0.0
    assert np.isnan(lowest[1])


def test_spi_against_a_reference_period_reads_drier_rain_as_negative() -> None:
    rain = np.random.default_rng(3).gamma(2.0, 50.0, (480, 3))
    assert np.allclose(ds.spi(rain, 12, reference=rain), ds.spi(rain, 12), equal_nan=True)
    drier = ds.spi(0.7 * rain[:240], 12, reference=rain)
    assert drier.shape == (240, 3)
    assert np.nanmean(drier) < -0.5
