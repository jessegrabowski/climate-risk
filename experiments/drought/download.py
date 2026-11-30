"""
Monthly ERA5 fields for the drought model (task 2026-11-28d, part 3), global, one request per block of years.

    precip   ERA5 monthly mean total precipitation, 0.25 degrees, 1979-2023 (two spare years for 12-month sums)
    soil     ERA5-Land monthly mean volumetric soil water, layer 1, 0.1 degrees, 1981-2023

Files already on disk are skipped. Usage: ``pixi run python experiments/drought/download.py precip|soil``
"""

import argparse
import fcntl
import logging

from pathlib import Path

from climate_risk.data import copernicus as cop

RAW = Path("data/raw/covariates/drought")
BLOCKS = {
    "precip": [(1979, 1989), (1990, 1999), (2000, 2009), (2010, 2023)],
    "soil": [(1981, 1989), (1990, 1999), (2000, 2009), (2010, 2016), (2017, 2023)],
}
_log = logging.getLogger("drought_downloads")


def request_for(kind: str, first: int, last: int) -> tuple[str, dict]:
    """Dataset name and request for one block."""
    years = list(range(first, last + 1))
    if kind == "precip":
        return cop.ERA5_SINGLE, cop.global_request(cop.era5_request(years, (0, 0, 0, 0)))
    request = cop.global_request(cop.era5_land_request(years, (0, 0, 0, 0)))
    return cop.ERA5_LAND, {**request, "variable": ["volumetric_soil_water_layer_1"]}


def main(kind: str) -> None:
    client = cop.make_client(cop.CDS_URL)
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / f"{kind}.lock").open("w") as lock:
        # A second run of the same kind waits here, then finds the files and requests nothing twice.
        fcntl.flock(lock, fcntl.LOCK_EX)
        for first, last in BLOCKS[kind]:
            dataset, request = request_for(kind, first, last)
            cop.retrieve(client, dataset, request, RAW / f"{kind}_{first}_{last}.nc")
            _log.info("%s %d-%d done", kind, first, last)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("cdsapi").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=list(BLOCKS))
    main(parser.parse_args().kind)
