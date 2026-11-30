"""
Drought indices from monthly fields: the standardized precipitation index and standardized monthly anomalies.

All functions take arrays whose first axis is time in whole months, starting in January, and work cell by cell.
"""

import numpy as np

from scipy.special import gammainc, ndtri

SPI_LIMIT = 3.5
MONTHS = 12


def rolling_sum(monthly: np.ndarray, window: int) -> np.ndarray:
    """Sum of the ``window`` months ending in each month; NaN until a full window exists."""
    total = np.cumsum(monthly, axis=0, dtype=np.float64)
    out = np.full(monthly.shape, np.nan)
    out[window - 1 :] = total[window - 1 :]
    out[window:] -= total[:-window]
    return out


def _gamma_scores(sample: np.ndarray) -> np.ndarray:
    """Standard normal scores of one calendar month's totals (years x cells) under a gamma fitted to them."""
    known = np.isfinite(sample)
    positive = known & (sample > 0)
    count = known.sum(axis=0)
    wet = positive.sum(axis=0)
    safe = np.where(positive, sample, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(positive, sample, 0.0).sum(axis=0) / wet
        spread = np.log(mean) - np.where(positive, np.log(safe), 0.0).sum(axis=0) / wet
        # Thom's approximation to the maximum likelihood shape.
        shape = (1.0 + np.sqrt(1.0 + 4.0 * spread / 3.0)) / (4.0 * spread)
        scale = mean / shape
        dry = 1.0 - wet / count
        below = gammainc(shape, np.where(known, sample, 0.0) / scale)
        scores = np.clip(ndtri(dry + (1.0 - dry) * below), -SPI_LIMIT, SPI_LIMIT)
    # A cell with hardly any wet years, or no spread among them, has no meaningful index.
    usable = (wet >= 10) & (spread > 1e-12)
    return np.where(known & usable, scores, np.nan)


def spi(monthly: np.ndarray, window: int) -> np.ndarray:
    """
    Standardized precipitation index of each month, over the ``window`` months ending there.

    Parameters
    ----------
    monthly : array of shape (months, ...)
        Precipitation totals, starting in January, one entry per month.
    window : int
        Number of months summed, such as 3 or 12.

    Returns
    -------
    index : array of the same shape
        Gamma distribution fitted separately per calendar month and cell over all years given (zero totals as a
        point mass), turned into standard normal scores and limited to +/- 3.5. NaN before the first full window and
        in cells with fewer than 10 wet years for that calendar month.
    """
    totals = rolling_sum(monthly, window)
    out = np.full(totals.shape, np.nan)
    for month in range(MONTHS):
        out[month::MONTHS] = _gamma_scores(totals[month::MONTHS])
    return out


def monthly_anomaly(values: np.ndarray) -> np.ndarray:
    """Each month minus its calendar-month mean over all years, divided by that month's standard deviation."""
    out = np.full(values.shape, np.nan)
    for month in range(MONTHS):
        sample = values[month::MONTHS].astype(np.float64)
        mean = sample.mean(axis=0)
        sd = sample.std(axis=0, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[month::MONTHS] = np.where(sd > 0, (sample - mean) / sd, np.nan)
    return out


def yearly_minimum(index: np.ndarray) -> np.ndarray:
    """Lowest value in each calendar year; NaN for a year with any month missing."""
    years = index.shape[0] // MONTHS
    return np.asarray(index[: years * MONTHS].reshape(years, MONTHS, *index.shape[1:]).min(axis=1))
