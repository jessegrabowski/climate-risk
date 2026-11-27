"""
Download CMIP6 monthly near-surface air temperature for the rx5day model set, one request at a time (task 27 Nov b, 5).

Each file is skipped if present. Failed requests are collected and listed at the end; three failures in a row stop the
run, so a licence or server problem does not send a hundred requests after it.

Usage: ``pixi run python experiments/emulator/download_tas.py [--first]``   (--first sends one request only)
"""

import logging
import sys

from pathlib import Path

import polars as pl

from climate_risk.data import cmip6_tas
from climate_risk.data.copernicus import CDS_URL, SourceFailed, make_client, retrieve

CACHE = Path("data")
DELTAS = Path("results/2026-11-24-cmip6-rx5day/country_deltas.parquet")
RESULTS = Path("results/2026-11-27b-emulator")
# The country table's scenario labels and the CDS experiment keys.
EXPERIMENT = {"ssp126": "ssp1_2_6", "ssp245": "ssp2_4_5", "ssp370": "ssp3_7_0", "ssp585": "ssp5_8_5"}
_log = logging.getLogger("tas_download")


def main(first_only: bool) -> None:
    pairs = pl.read_parquet(DELTAS).select("model", "scenario").unique()
    # The rx5day files spell models as in the CMIP6 archive; the CDS keys are lower case with underscores.
    names = {m: m.lower().replace("-", "_") for m in pairs["model"].unique()}
    wanted = [(names[m], EXPERIMENT[s]) for m, s in pairs.iter_rows()]
    wanted += [(name, "historical") for name in names.values()]
    plan, missing = cmip6_tas.plan_requests(cmip6_tas.fetch_constraints(), wanted)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(missing, schema=["model", "experiment"], orient="row").write_csv(RESULTS / "missing_temperature.csv")
    usable = {r["model"] for r in plan if r["experiment"] == "historical"}
    plan = [r for r in plan if r["model"] in usable]  # a scenario without its own baseline cannot be used
    plan.sort(key=lambda r: (r["model"], r["experiment"] != "historical", r["experiment"]))
    _log.info("%d requests, %d wanted pairs not offered", len(plan), len(missing))
    if first_only:
        plan = plan[:1]

    client = make_client(CDS_URL)
    directory = cmip6_tas.raw_directory(CACHE)
    failed, in_a_row = [], 0
    for number, request in enumerate(plan, 1):
        target = directory / f"{request['model']}_{request['experiment']}.zip"
        try:
            retrieve(client, cmip6_tas.DATASET, request, target)
            in_a_row = 0
            _log.info("ok %d/%d %s (%.0f MB)", number, len(plan), target.name, target.stat().st_size / 1e6)
        except SourceFailed as error:
            failed.append(target.name)
            in_a_row += 1
            _log.error("%d/%d %s: %s", number, len(plan), target.name, str(error)[-400:])
            if in_a_row == 3:
                raise
    _log.info("finished; failed: %s", failed or "none")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main("--first" in sys.argv)
