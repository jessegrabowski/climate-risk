"""
Physical river-flood events from daily discharge: runs of high flow in single cells, clustered into events.

The rule has two steps. A cell *episode* is a run of at least ``MIN_DAYS`` consecutive days with discharge above the
cell's return level. Episodes of one country belong to the same event if their cells are at most ``REACH`` cells apart
in both directions and fewer than ``GAP + 1`` quiet days separate them; membership chains from episode to episode.
Days are integers counted from any fixed date, and the columns of the lattice wrap around the date line.
"""

import numpy as np
import polars as pl

from scipy import sparse
from scipy.sparse.csgraph import connected_components

MIN_DAYS = 3
REACH = 2
GAP = 2


def runs(above: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs of true values along time.

    Parameters
    ----------
    above : bool array of shape (days, cells)
        Whether each cell is above its level on each day.

    Returns
    -------
    cell, first, last : arrays
        Column of ``above``, first and last day index (inclusive) of every run, ordered by cell and then time.
    """
    padded = np.zeros((above.shape[1], above.shape[0] + 2), dtype=np.int8)
    padded[:, 1:-1] = above.T
    step = np.diff(padded, axis=1)
    cell, first = np.nonzero(step == 1)
    _, after = np.nonzero(step == -1)
    return cell, first, after - 1


def episodes(pieces: pl.DataFrame, min_days: int = MIN_DAYS) -> pl.DataFrame:
    """
    Join runs that continue each other (such as across New Year) and keep those long enough.

    Parameters
    ----------
    pieces : DataFrame
        Runs with columns ``cell``, ``first`` and ``last``.
    min_days : int
        Shortest run, in days, that counts.

    Returns
    -------
    episodes : DataFrame
        The same columns, one row per episode.
    """
    return (
        pieces.sort("cell", "first")
        .with_columns(
            (pl.col("first") != pl.col("last").shift(1).over("cell") + 1).fill_null(True).cum_sum().alias("run")
        )
        .group_by("run", maintain_order=True)
        .agg(pl.col("cell").first(), pl.col("first").min(), pl.col("last").max())
        .filter(pl.col("last") - pl.col("first") + 1 >= min_days)
        .drop("run")
    )


def cluster(table: pl.DataFrame, columns: int, reach: int = REACH, gap: int = GAP) -> np.ndarray:
    """
    Event number of every episode.

    Parameters
    ----------
    table : DataFrame
        Episodes with ``row``, ``column``, ``country``, ``first`` and ``last``.
    columns : int
        Number of columns of the lattice, for wrapping at the date line.
    reach : int
        Largest distance in cells, in either direction, between linked episodes.
    gap : int
        Largest number of quiet days between linked episodes.

    Returns
    -------
    event : array of int
        One label per row of ``table``, numbered from 0.
    """
    indexed = table.select("row", "column", "country", "first", "last").with_row_index("episode")
    heads, tails = [], []
    for down in range(reach + 1):
        for across in range(-reach, reach + 1):
            if down == 0 and across < 0:
                continue  # the same pair is found from the other side
            moved = indexed.with_columns(
                (pl.col("row") + down).alias("row"), ((pl.col("column") + across) % columns).alias("column")
            )
            linked = moved.join(indexed, on=["row", "column", "country"], suffix="_other").filter(
                (pl.col("first_other") - pl.col("last") <= gap + 1)
                & (pl.col("first") - pl.col("last_other") <= gap + 1)
            )
            heads.append(linked["episode"].to_numpy())
            tails.append(linked["episode_other"].to_numpy())
    head, tail = np.concatenate(heads), np.concatenate(tails)
    graph = sparse.coo_matrix((np.ones(len(head), dtype=np.int8), (head, tail)), shape=(table.height, table.height))
    return np.asarray(connected_components(graph, directed=False)[1])
