import numpy as np

from climate_risk.data.global_population import AVAILABLE_EPOCHS, _groups, nearest_epoch


def test_years_before_the_first_epoch_use_the_first():
    assert nearest_epoch(1979) == AVAILABLE_EPOCHS[0]


def test_a_year_takes_the_closest_epoch():
    assert nearest_epoch(2002) == 2000
    assert nearest_epoch(2023) == 2025


def test_runs_of_equal_index_are_grouped_and_outside_targets_dropped():
    index = np.array([-1, -1, 0, 0, 0, 1, 3, 3])

    starts, targets = _groups(index, size=3)

    assert starts.tolist() == [2, 5]
    assert targets.tolist() == [0, 1]
