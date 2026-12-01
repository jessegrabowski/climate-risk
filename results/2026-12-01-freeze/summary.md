# Freeze and package of the main specification (task 1 Dec, part A)

**Answer: done. `pixi run run-country <ISO3|sea>` reproduces the 1 Dec Laos rows exactly, from the saved fits.**

## Check (Laos, loss version b, 89%)
| | 1 Dec | `run-country LAO` |
|---|---|---|
| Today, yearly priced loss, million US$ | 81 (26-161) | 80.6 (26.0-160.6) |
| Loss ratio, 2 C / 4 C | 1.3 / 2.0 | 1.28 / 1.97 |
| Count ratio, 2 C / 4 C | 1.07 / 1.20 | 1.07 / 1.20 |

- All 365 Laos rows, and all 209 Southeast Asia rows that existed before, equal the saved 1 Dec table to its printed precision.
- The changed `project.py` gives byte-identical tables for both earlier scenario folders (with and without `--tail`).
- Tests 1265 passed, 31 skipped; mypy clean; one old lint warning (`geophysical_control.py`); lock file up to date.

## What it is
- Tag `climate-module-v1` (annotated, local only) on `6898292`. The command is in the commit after the tag, so a run records both.
- Output in `results/runs/<ISO3>/<UTC time>/` (ignored by git): `today.csv`, `scenario_ratios.csv`, `return_periods.csv`, all projection rows, and `run.json` (commit, tag, seeds, command, hashes of the files opened under `data/` and `results/`). A run takes about a minute.
- Nothing is refitted, and the earlier result folders are not written to.

## Read before using
- **The freeze does not back up the fits.** The `.nc` files are only on this PC and not in git; a refit would overwrite them. The hashes show that a file changed but cannot restore it.
- **Southeast Asia return periods are new** (not in earlier tables): countries share the drawn weather year, loss chance and size are otherwise drawn separately per country. Not checked against the record.
- **Large-country tails are not usable:** India's once-in-100-years loss at SSP5-8.5 end-century comes out near 3,700 billion US$, 32 times today's.
- Countries outside the case set and Southeast Asia run (tried: India), but their results have not been checked against the record here.
- Dollar levels are not reliable; read ratios and orders of magnitude. Return-period losses are single pooled values without a range.
