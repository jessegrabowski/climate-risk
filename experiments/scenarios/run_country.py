"""
One country's (or Southeast Asia's) results from the frozen main specification: today, scenarios, return periods.

Reads the saved fits only; nothing is refitted. Losses use the skewed, size-dependent size model (``project.py
--tail``). Writes to ``results/runs/<ISO3>/<UTC time>/`` (not tracked by git):

    today.csv            expected yearly disaster count and priced loss at 2023 conditions, 89% ranges
    scenario_ratios.csv  counts, losses and drought-start chance as ratios to today, 89% ranges
    return_periods.csv   yearly loss exceeded once in 10 and 100 years (pooled single values, no range)
    projections.csv      every case, variant and loss version, as written by ``project.py``
    inputs.csv, beyond_observed.csv
    run.json             commit, tag, seeds, command line and a hash of every file read under data/ and results/

Loss version b (hazard-driven chance of a priced loss) is the one to use; a and d are kept for comparison. Dollar
levels are not reliable: read ratios and orders of magnitude.

With ``--year`` and ``--ssp`` it writes instead the loss curve of that year (``experiments/fiscal/``): ``curve.csv``,
``curve.png`` and ``run.json``.

Usage: ``pixi run run-country <ISO3|sea> [--year <YYYY> --ssp <1|2|3|5>]``
"""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys

from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from file_log import FileLog

RUNS = Path("results/runs")
TAG = "climate-module-v1"
SCENARIOS = ["2.0 C", "4.0 C", "ssp245 2041-2060", "ssp585 2081-2100"]
VERSION = "b"


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout.strip()


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tables(out: Path, name: str) -> None:
    """The three requested tables, cut from ``projections.csv``."""
    rows = pl.read_csv(out / "projections.csv", infer_schema_length=None).filter(pl.col("ISO") == name)
    central = rows.filter(pl.col("variant") == "central")
    headline = ["events", f"loss_{VERSION}_musd"]
    today = central.filter(pl.col("case") == "baseline 2023", pl.col("quantity").is_in(headline))
    today.select("ISO", "quantity", "median", "lb", "ub").write_csv(out / "today.csv")

    drought = ["drought_start_chance", "expected_drought_starts"]
    ratios = central.filter(pl.col("case").is_in(SCENARIOS), pl.col("quantity").is_in([*headline, *drought]))
    missing = set(SCENARIOS) - set(ratios["case"])
    if missing:
        raise ValueError(f"cases absent from projections.csv: {sorted(missing)}")
    ratios.select("ISO", "case", "quantity", "ratio", "ratio_lb", "ratio_ub").write_csv(out / "scenario_ratios.csv")

    periods = [f"loss_{VERSION}_{period}yr_musd" for period in (10, 100)]
    returns = central.filter(pl.col("case").is_in(["baseline 2023", *SCENARIOS]), pl.col("quantity").is_in(periods))
    base = returns.filter(pl.col("case") == "baseline 2023").select("quantity", today="median")
    returns.join(base, on="quantity", maintain_order="left").select(
        "ISO", "case", "quantity", loss_musd="median", ratio_to_today=pl.col("median") / pl.col("today")
    ).write_csv(out / "return_periods.csv", float_precision=4)


def main() -> None:
    parser = argparse.ArgumentParser(prog="pixi run run-country", description=__doc__.split("\n")[1])
    parser.add_argument("country", help="ISO3 code of a country in the panel, or 'sea'")
    parser.add_argument("--year", type=int, help="target year of a loss curve (2023-2100; 2023 is today); needs --ssp")
    parser.add_argument("--ssp", type=int, choices=(1, 2, 3, 5), help="pathway of a loss curve; needs --year")
    arguments = parser.parse_args()
    if (arguments.year is None) != (arguments.ssp is None):
        parser.error("--year and --ssp go together")
    if arguments.year is not None and not 2023 <= arguments.year <= 2100:
        parser.error("--year must lie in 2023-2100")
    name = "sea" if arguments.country.lower() == "sea" else arguments.country.upper()
    started = datetime.now(UTC)
    commit, changed = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")

    with FileLog([Path("data"), Path("results")], ignore=[RUNS]) as log:
        import project  # imported inside the log, so that files read on import are recorded

        panel = set(project.build_panel()["ISO"].unique())
        if name != "sea" and name not in panel:
            raise SystemExit(f"{name} is not in the panel. Give an ISO3 code such as LAO, or 'sea'.")
        out = RUNS / name / started.strftime("%Y%m%dT%H%M%SZ")
        out.mkdir(parents=True)
        (RUNS / ".gitignore").write_text("*\n")
        members = [c for c in project.SEA if c in panel] if name == "sea" else [name]
        curve = None
        if arguments.year is not None:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fiscal"))
            import run_curve

            curve = run_curve.run(name, members, arguments.year, arguments.ssp, out)
        else:
            project.project(
                out,
                skewed=True,
                report=members,
                return_periods=[] if name == "sea" else [name],
                region_return_periods=name == "sea",
            )
        read = log.files()

    if curve is None:
        tables(out, name)
    record = {
        "country": name,
        "started_utc": started.isoformat(timespec="seconds"),
        "command": shlex.join(["pixi", "run", "run-country", *sys.argv[1:]]),
        "commit": commit,
        "uncommitted_changes_to_tracked_files": changed.splitlines(),
        "model_tag": TAG,
        "model_tag_commit": git("rev-parse", f"{TAG}^{{commit}}"),
        "seeds": {
            "climate_model_pairing": 1,
            "return_periods_country": 2,
            "return_periods_region_weather_year": 3,
            "return_periods_region_member": "[4, position in SEA]",
            "saved_fits": 1,
        },
        "draws": project.DRAWS,
        "simulated_years_per_draw": project.YEARS_PER_DRAW,
        "loss_version": VERSION,
        "size_model": "skewed, size-dependent (--tail)",
        "pixi_lock_sha256": sha256(Path("pixi.lock")),
        "files_read_sha256": {str(path): sha256(path) for path in read},
    }
    if curve is not None:  # the scenario-table settings above do not describe a curve
        for key in ("seeds", "simulated_years_per_draw", "loss_version", "size_model"):
            del record[key]
        record |= curve
        record["seeds"]["saved_fits"] = 1
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    with pl.Config(tbl_rows=40, tbl_hide_dataframe_shape=True, fmt_str_lengths=40):
        shown = ("curve",) if curve is not None else ("today", "scenario_ratios", "return_periods")
        for table in shown:
            shown_table = pl.read_csv(out / f"{table}.csv")
            if table == "curve":
                shown_table = shown_table.select(
                    "case",
                    "quantity",
                    "headline_usd2025",
                    "headline_pct_gdp",
                    "perdraw_lb_usd2025",
                    "perdraw_ub_usd2025",
                )
            print(table, shown_table, sep="\n")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
