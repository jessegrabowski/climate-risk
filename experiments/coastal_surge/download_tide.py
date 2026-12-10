"""
GTSM-ERA5 total water level (tide + surge + mean sea level), daily maximum, one request per year, 1981-2024.

Same Copernicus dataset and version as the surge files (sis-water-level-change-timeseries-cmip6). Needs ~/.cdsapirc
(the key is never printed). Usage: ``pixi run python experiments/coastal_surge/download_tide.py [YEAR ...]``
Files: data/raw/covariates/gtsm_total_water_level/total_water_level_dailymax_<year>.zip (skips finished years).
"""

import logging
import sys

from pathlib import Path

from climate_risk.data import copernicus as cop
from climate_risk.data import gtsm

TARGET = Path("data/raw/covariates/gtsm_total_water_level")
_log = logging.getLogger("tide_download")


def request(year: int) -> dict:
    return {**gtsm.gtsm_surge_request(year), "variable": ["total_water_level"]}


def main() -> None:
    years = [int(a) for a in sys.argv[1:]] or list(range(1981, 2025))
    client = cop.make_client(cop.CDS_URL)
    for year in years:
        cop.retrieve(client, gtsm.GTSM_DATASET, request(year), TARGET / f"total_water_level_dailymax_{year}.zip")
        _log.info("total water level %d done", year)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("cdsapi").setLevel(logging.WARNING)
    main()
