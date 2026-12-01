"""
Download the CMIP6 years that the two earlier windows left out, so any target year can be built (task 1 Dec b, 4).

For every temperature and monthly-rain scenario file already on disk: the same model and experiment for the missing
years (temperature 2015-2040 and 2061-2080; rain 2015-2039 and 2061-2079). The historical files already cover
1995-2014. The wettest-5-day index on disk already holds 2015-2100 and needs nothing.

Two requests at a time. Files already present are skipped; three failures in a row stop the run.
Usage: ``pixi run python experiments/fiscal/download_years.py``
"""

import logging
import sys
import threading

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from climate_risk.data import cmip6_pr, cmip6_tas
from climate_risk.data.copernicus import CDS_URL, SourceFailed, make_client, retrieve

CACHE = Path("data")
WORKERS = 2
# Years not in the files of the first download (temperature kept 2041-2060, 2081-2100; rain one year earlier too).
GAPS = {
    "tas": (cmip6_tas, cmip6_tas.VARIABLE, [*range(2015, 2041), *range(2061, 2081)]),
    "pr": (cmip6_pr, cmip6_pr.VARIABLE, [*range(2015, 2040), *range(2061, 2080)]),
}
_log = logging.getLogger("download_years")


def gap_directory(kind: str) -> Path:
    return CACHE / "raw" / "covariates" / f"cmip6_{kind}_gaps"


def plan() -> list[tuple[dict, Path]]:
    constraints = cmip6_tas.fetch_constraints()
    out = []
    for kind, (module, variable, years) in GAPS.items():
        offered: dict[tuple[str, str], set[int]] = {}
        for block in constraints:
            if variable not in block.get("variable", []) or "monthly" not in block.get("temporal_resolution", []):
                continue
            for model in block["model"]:
                for experiment in block["experiment"]:
                    offered.setdefault((model, experiment), set()).update(int(y) for y in block["year"])
        for archive in sorted(module.raw_directory(CACHE).glob("*.zip")):
            model, _, scenario = archive.stem.partition("_ssp")
            if not scenario:
                continue  # a historical file
            experiment = f"ssp{scenario}"
            if not set(years) <= offered.get((model, experiment), set()):
                _log.warning("%s %s %s: years not offered", kind, model, experiment)
                continue
            request = {
                "temporal_resolution": "monthly",
                "experiment": experiment,
                "variable": variable,
                "model": model,
                "year": [str(year) for year in years],
                "month": cmip6_tas.MONTHS,
            }
            out.append((request, gap_directory(kind) / archive.name))
    return out


def main() -> None:
    requests = plan()
    _log.info("%d requests", len(requests))
    local = threading.local()
    failed: list[str] = []
    in_a_row = [0]

    def one(item: tuple[dict, Path]) -> None:
        request, target = item
        if in_a_row[0] >= 3:
            return
        if not hasattr(local, "client"):
            local.client = make_client(CDS_URL)
        try:
            retrieve(local.client, cmip6_tas.DATASET, request, target)
            in_a_row[0] = 0
            _log.info("ok %s/%s (%.0f MB)", target.parent.name, target.name, target.stat().st_size / 1e6)
        except SourceFailed as error:
            failed.append(f"{target.parent.name}/{target.name}")
            in_a_row[0] += 1
            _log.error("%s/%s: %s", target.parent.name, target.name, str(error)[-400:])

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, requests))
    present = sum(target.exists() for _, target in requests)
    _log.info("finished: %d of %d present; failed: %s", present, len(requests), failed or "none")
    if present < len(requests):
        sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
