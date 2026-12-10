"""
ERA5 and ERA5-Land monthly fields for 2024 (task 9 Dec; ERA5 so far ends in 2023, the Morocco and Zambia 2024 tests need 2024).

Three global requests, one after the other (never more than one job on the Copernicus account from here):
    precip_2024_2024.nc   ERA5 monthly mean total precipitation
    t2m_2024_2024.nc      ERA5 monthly mean 2 m temperature
    soil_2024_2024.nc     ERA5-Land monthly mean volumetric soil water, layer 1
Same request forms as ``drought/download.py`` and ``drought_damage/download.py``; files already on disk are skipped.

Usage: ``pixi run python experiments/drought_output/download.py``
"""

import fcntl
import logging

from pathlib import Path

from climate_risk.data import copernicus as cop

RAW = Path("data/raw/covariates/drought")
YEARS = [2024]
_log = logging.getLogger("drought_output_downloads")


def main() -> None:
    client = cop.make_client(cop.CDS_URL)
    RAW.mkdir(parents=True, exist_ok=True)
    precip = cop.global_request(cop.era5_request(YEARS, (0, 0, 0, 0)))
    t2m = {**precip, "variable": ["2m_temperature"]}
    soil = {
        **cop.global_request(cop.era5_land_request(YEARS, (0, 0, 0, 0))),
        "variable": ["volumetric_soil_water_layer_1"],
    }
    jobs = [("precip", cop.ERA5_SINGLE, precip), ("t2m", cop.ERA5_SINGLE, t2m), ("soil", cop.ERA5_LAND, soil)]
    with (RAW / "drought_output.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for kind, dataset, request in jobs:
            cop.retrieve(client, dataset, request, RAW / f"{kind}_{YEARS[0]}_{YEARS[-1]}.nc")
            _log.info("%s %d done", kind, YEARS[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("cdsapi").setLevel(logging.WARNING)
    main()
