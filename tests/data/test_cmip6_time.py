import numpy as np
import pytest

from climate_risk.data.cmip6_time import year_and_month


def test_a_gregorian_calendar_is_read_with_leap_days():
    years, months = year_and_month(np.array([0.0, 59.0, 365.0, 366.0]), "days since 1850-1-1", "proleptic_gregorian")

    assert years.tolist() == [1850, 1850, 1851, 1851]
    assert months.tolist() == [1, 3, 1, 1]


def test_a_no_leap_calendar_has_no_29_february():
    # Day 59 is 1 March in a year of 365 days, and day 365 is 1 January of the next.
    years, months = year_and_month(np.array([0.0, 58.0, 59.0, 365.0, 730.0]), "days since 2000-01-01", "noleap")

    assert years.tolist() == [2000, 2000, 2000, 2001, 2002]
    assert months.tolist() == [1, 2, 3, 1, 1]


def test_an_all_leap_calendar_has_a_29_february_every_year():
    years, months = year_and_month(np.array([59.0, 60.0, 366.0]), "days since 2001-01-01", "all_leap")

    assert years.tolist() == [2001, 2001, 2002]
    assert months.tolist() == [2, 3, 1]


def test_a_360_day_calendar_has_months_of_30_days():
    years, months = year_and_month(np.array([14.0, 30.0, 359.0, 360.0]), "days since 1850-01-01", "360_day")

    assert years.tolist() == [1850, 1850, 1850, 1851]
    assert months.tolist() == [1, 2, 12, 1]


def test_a_reference_date_inside_the_year_moves_every_stamp():
    years, months = year_and_month(np.array([0.0, 31.0, 200.0]), "days since 1850-07-01 00:00:00", "360_day")

    assert years.tolist() == [1850, 1850, 1851]
    assert months.tolist() == [7, 8, 1]


def test_the_stamp_in_the_middle_of_a_month_stays_in_it():
    _, months = year_and_month(np.array([15.5, 45.0]), "days since 1850-01-01", "noleap")

    assert months.tolist() == [1, 2]


def test_offsets_that_are_not_days_are_refused():
    with pytest.raises(ValueError, match="day offsets"):
        year_and_month(np.array([0.0]), "hours since 1850-01-01", "standard")


def test_a_calendar_that_is_not_known_is_refused():
    with pytest.raises(ValueError, match="not read"):
        year_and_month(np.array([0.0]), "days since 1850-01-01", "julian")
