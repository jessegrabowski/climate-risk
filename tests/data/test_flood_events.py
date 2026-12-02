import numpy as np
import polars as pl

from climate_risk.data import flood_events as fe


def make(rows: list[tuple[int, int, int, int, int]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["row", "column", "country", "first", "last"], orient="row")


def test_runs_finds_each_stretch_in_each_cell() -> None:
    above = np.array([[1, 0], [1, 1], [0, 1], [1, 1]], dtype=bool)

    cell, first, last = fe.runs(above)

    assert cell.tolist() == [0, 0, 1]
    assert first.tolist() == [0, 3, 1]
    assert last.tolist() == [1, 3, 3]


def test_episodes_joins_runs_that_touch_and_drops_short_ones() -> None:
    pieces = pl.DataFrame({"cell": [1, 1, 1, 2], "first": [364, 366, 400, 367], "last": [365, 366, 401, 369]})

    kept = fe.episodes(pieces)

    assert kept.sort("cell").rows() == [(1, 364, 366), (2, 367, 369)]


def test_episodes_close_in_space_and_time_are_one_event() -> None:
    # Neighbouring cells; the second starts after two quiet days.
    labels = fe.cluster(make([(5, 5, 1, 0, 2), (6, 7, 1, 5, 7)]), columns=100)

    assert labels[0] == labels[1]


def test_three_quiet_days_three_cells_or_a_border_separate_events() -> None:
    base = (5, 5, 1, 0, 2)
    later, far, abroad = (5, 5, 1, 6, 8), (5, 8, 1, 0, 2), (5, 6, 2, 0, 2)

    labels = fe.cluster(make([base, later, far, abroad]), columns=100)

    assert len(set(labels.tolist())) == 4


def test_events_chain_and_wrap_around_the_date_line() -> None:
    labels = fe.cluster(make([(5, 99, 1, 0, 2), (5, 1, 1, 1, 3), (5, 3, 1, 4, 6)]), columns=100)

    assert len(set(labels.tolist())) == 1
