"""
Downloads for task 2026-11-28c. Every step skips what is already on disk, so it can be stopped and restarted.

    adt      ADT-HURSAT storm files (public Google Cloud bucket) for the storms of the physical set and all others
    surge    GTSM daily maximum surge, one request per year, 1981-2024

Daily ERA5 rainfall is fetched by ``storm_rain.py``, which reduces each year at once and deletes the raw file.

Usage: ``pixi run python experiments/storm_intensity_v2/download.py adt|surge``
"""

import argparse
import logging

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from climate_risk.data import adt_hursat, gtsm
from climate_risk.data import copernicus as cop

RAW = Path("data/raw/covariates")
ADT = RAW / "adt_hursat"
GTSM = RAW / "gtsm"
YEARS = range(1981, 2025)
_log = logging.getLogger("storm_downloads")


def fetch_file(url: str, target: Path) -> str:
    """Download one file unless present. Returns "kept", "saved" or "absent"."""
    if target.exists():
        return "kept"
    response = requests.get(url, timeout=120)
    if response.status_code == 404:
        return "absent"
    response.raise_for_status()
    partial = target.with_suffix(target.suffix + ".part")
    partial.write_bytes(response.content)
    partial.replace(target)
    return "saved"


def do_adt() -> None:
    folder = ADT / "history-files"
    folder.mkdir(parents=True, exist_ok=True)
    listing = adt_hursat.ADT_HURSAT_STORMS.path(ADT)
    fetch_file(adt_hursat.ADT_HURSAT_STORMS.url, listing)
    names = [sid for sid in adt_hursat.read_storm_ids(listing) if int(sid[:4]) >= 1980]
    with ThreadPoolExecutor(8) as pool:
        outcomes = list(pool.map(lambda sid: fetch_file(adt_hursat.storm_file_url(sid), folder / f"{sid}.nc"), names))
    _log.info(f"listed {len(names)}: " + ", ".join(f"{key} {outcomes.count(key)}" for key in set(outcomes)))


def do_surge() -> None:
    client = cop.make_client(cop.CDS_URL)
    for year in YEARS:
        cop.retrieve(client, gtsm.GTSM_DATASET, gtsm.gtsm_surge_request(year), GTSM / f"surge_dailymax_{year}.zip")
        _log.info("surge %d done", year)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("cdsapi").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["adt", "surge"])
    {"adt": do_adt, "surge": do_surge}[parser.parse_args().step]()
