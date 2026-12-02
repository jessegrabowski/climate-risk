import numpy as np

FIXED_CALENDARS = {
    "noleap": (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31),
    "365_day": (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31),
    "all_leap": (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31),
    "366_day": (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31),
    "360_day": (30,) * 12,
}


def year_and_month(offsets: np.ndarray, units: str, calendar: str = "standard") -> tuple[np.ndarray, np.ndarray]:
    """
    Calendar year and month of each time stamp in a CMIP6 file.

    CMIP6 models keep their own calendars, and a 360-day or no-leap calendar has dates that pandas and numpy cannot
    hold, so the file's day offsets are read here without them. Only day offsets are read.

    Parameters
    ----------
    offsets : array
        Days since the reference date in ``units``.
    units : str
        ``days since YYYY-MM-DD``, optionally followed by a clock time.
    calendar : str, optional
        The CF calendar name. The gregorian ones (``standard``, ``gregorian``, ``proleptic_gregorian``) are read as
        proleptic gregorian, and ``noleap``, ``365_day``, ``all_leap``, ``366_day`` and ``360_day`` by their month
        lengths. Default ``standard``.

    Returns
    -------
    years, months : tuple of arrays
        Integers, with months from 1 to 12.
    """
    unit, _, reference = units.partition(" since ")
    if unit != "days":
        raise ValueError(f"Only day offsets are read, got {units!r}")
    year, month, day = (int(part) for part in reference.split()[0].split("T")[0].split("-"))
    days = np.floor(np.asarray(offsets, dtype="float64")).astype("int64")

    if calendar in FIXED_CALENDARS:
        lengths = np.array(FIXED_CALENDARS[calendar])
        starts = np.concatenate([[0], np.cumsum(lengths)])
        total = days + starts[month - 1] + day - 1
        years = year + total // starts[-1]
        months = np.searchsorted(starts, total % starts[-1], side="right")
        return years, months

    if calendar not in ("standard", "gregorian", "proleptic_gregorian"):
        raise ValueError(f"Calendar {calendar!r} is not read")
    stamps = np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", "D") + days.astype("timedelta64[D]")
    years = stamps.astype("datetime64[Y]").astype("int64") + 1970
    months = stamps.astype("datetime64[M]").astype("int64") % 12 + 1

    return years, months
