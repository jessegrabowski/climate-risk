"""
Download CMIP6 monthly precipitation for the models with temperature on disk, two requests at a time (queue Q6).

Each file is skipped if present. Three failures in a row stop the run.

Usage: ``pixi run python experiments/scenarios/download_pr.py``
"""

import logging
import sys
import threading

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from climate_risk.data import cmip6_pr, cmip6_tas
from climate_risk.data.copernicus import CDS_URL, SourceFailed, make_client, retrieve

CACHE = Path("data")
RESULTS = Path("results/2026-11-30-scenarios")
WORKERS = 2
_log = logging.getLogger("pr_download")


def wanted_pairs() -> list[tuple[str, str]]:
    """(model, experiment) of every temperature file whose model also has a historical file."""
    pairs = []
    for archive in cmip6_tas.raw_directory(CACHE).glob("*.zip"):
        model, _, experiment = archive.stem.partition("_ssp")
        pairs.append((model, f"ssp{experiment}") if experiment else (model.removesuffix("_historical"), "historical"))
    based = {model for model, experiment in pairs if experiment == "historical"}
    projected = {model for model, experiment in pairs if experiment != "historical"}
    return [(model, experiment) for model, experiment in pairs if model in based & projected]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    plan, missing = cmip6_pr.plan_requests(cmip6_tas.fetch_constraints(), wanted_pairs())
    pl.DataFrame(missing, schema=["model", "experiment"], orient="row").write_csv(RESULTS / "missing_precipitation.csv")
    usable = {r["model"] for r in plan if r["experiment"] == "historical"}
    plan = sorted((r for r in plan if r["model"] in usable), key=lambda r: (r["model"], r["experiment"]))
    _log.info("%d requests, %d wanted pairs not offered", len(plan), len(missing))

    directory = cmip6_pr.raw_directory(CACHE)
    local = threading.local()
    failed: list[str] = []
    in_a_row = [0]

    def one(request: dict) -> None:
        if in_a_row[0] >= 3:
            return
        if not hasattr(local, "client"):
            local.client = make_client(CDS_URL)
        target = directory / f"{request['model']}_{request['experiment']}.zip"
        try:
            retrieve(local.client, cmip6_tas.DATASET, request, target)
            in_a_row[0] = 0
            _log.info("ok %s (%.0f MB)", target.name, target.stat().st_size / 1e6)
        except SourceFailed as error:
            failed.append(target.name)
            in_a_row[0] += 1
            _log.error("%s: %s", target.name, str(error)[-400:])

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, plan))
    present = sum((directory / f"{r['model']}_{r['experiment']}.zip").exists() for r in plan)
    _log.info("finished: %d of %d present; failed: %s", present, len(plan), failed or "none")
    if present < len(plan):
        sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
