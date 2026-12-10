"""
ERA5 monthly mean 2 m air temperature, global, 1979-2023 (task 8 Dec, part b: SPEI needs temperature for evaporation).

Same blocks and request form as ``experiments/drought/download.py precip``; files already on disk are skipped.
Usage: ``pixi run python experiments/drought_damage/download.py``
"""

import fcntl
import logging

from pathlib import Path

from climate_risk.data import copernicus as cop

RAW = Path("data/raw/covariates/drought")
BLOCKS = [(1979, 1989), (1990, 2023)]  # 1979-1989 is already on disk; the rest as one request (one job at a time)
_log = logging.getLogger("drought_damage_downloads")


def main() -> None:
    client = cop.make_client(cop.CDS_URL)
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / "t2m.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for first, last in BLOCKS:
            request = cop.global_request(cop.era5_request(list(range(first, last + 1)), (0, 0, 0, 0)))
            request["variable"] = ["2m_temperature"]
            cop.retrieve(client, cop.ERA5_SINGLE, request, RAW / f"t2m_{first}_{last}.nc")
            _log.info("t2m %d-%d done", first, last)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("cdsapi").setLevel(logging.WARNING)
    main()
