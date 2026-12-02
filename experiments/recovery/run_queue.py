"""
The fits of steps 2 to 4 of task 2 Dec c as one queue; worker ``w`` of ``n`` takes every n-th job. Each job writes its own
file under ``results/2026-12-02c-priors-baseline/jobs/`` and is skipped when that file exists, so a worker can be restarted.

Usage: ``pixi run python experiments/recovery/run_queue.py <w> <n>``
"""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_level
import run_null

NULL_VARIANTS = ("base", "drop_share", "rain_alone", "within_z", "storm_rows")
NOYEAR_VARIANTS = ("base", "centred_year", "accept99")


def queue() -> list[str]:
    jobs = [f"null_base_{k}" for k in range(5)] + [f"noyear_base_{k}" for k in range(5)]
    jobs += [f"lvl_{k}" for k in range(20)]
    jobs += [f"null_{v}_{k}" for v in NULL_VARIANTS[1:] for k in range(5)]
    jobs += [f"noyear_{v}_{k}" for v in NOYEAR_VARIANTS[1:] for k in range(5)]
    return jobs


def run(job: str) -> None:
    if job.startswith("lvl_"):
        run_level.run(int(job.removeprefix("lvl_")))
    else:
        run_null.run(job)


if __name__ == "__main__":
    worker, workers = int(sys.argv[1]), int(sys.argv[2])
    if len(sys.argv) > 3 and sys.argv[3] == "--list":
        print("\n".join(queue()[worker::workers]))
    else:
        for name in queue()[worker::workers]:
            run(name)
