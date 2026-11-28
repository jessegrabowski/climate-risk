# Flood event pipeline on 28 of 46 river-flow years (task 28 Nov d, part 4)

**Answer: the pipeline works and finds the large floods checked, but matching by country and date alone is weak. EM-DAT floods have a physical partner 57% of the time, against 45% when their dates are moved by a year. Only that 12-point gap is evidence of real matching.** All numbers are provisional: the 5-year level is fitted on 1980-95 and 2014-25 only.

## Rule
- **River cell:** 0.05-degree GloFAS v5.0 cell with a 5-year return level of at least 100 m³/s (660,354 cells, 178 countries). Gumbel fit by L-moments on annual maxima.
- **Cell episode:** flow above that level on at least 3 days in a row (runs continuing over New Year are joined).
- **Event:** episodes of one country, at most 2 cells apart, with at most 2 quiet days between; links chain. Tested in `tests/data/test_flood_events.py`.
- **People near:** GHS-POP within one cell (about 5 km) of the event's cells, same country.
- **Match:** same country, dates overlapping with 7 days' slack either side.

## What it finds
65,388 events (23,944 with 10,000+ people near; 9,738 with 100,000+). Median 4 days and 7 cells. Per country-year: median 1, mean 13; 42% of country-years have none. Russia, Canada, Brazil and the United States have the most. Events per year: 2,411 (1980-95) and 2,235 (2014-25).

## Matching to EM-DAT floods (2,864 floods in covered dates)
| Events counted | EM-DAT floods matched | Same, dates moved a year | Physical events matched | Same, dates moved |
|---|---|---|---|---|
| All | 57% | 45% | 27% of 65,388 | 20% |
| 10,000+ people near | 51% | 39% | 36% of 23,944 | 25% |
| 100,000+ people near | 39% | 30% | 44% of 9,738 | 32% |

| EM-DAT type (all events) | Floods | Matched | Dates moved |
|---|---|---|---|
| Riverine | 674 | 63% | 46% |
| General | 1,686 | 59% | 47% |
| Flash | 477 | 45% | 36% |
| Coastal (few) | 27 | 44% | 20% |

## Worked examples
| | EM-DAT | Largest physical events | Result |
|---|---|---|---|
| Pakistan 2022 | 1 flood, 14 Jun-14 Sep | 18 Aug-5 Sep (224 cells, 2.0 million near); 21-25 Jul (2.1 million) | matched; 32 events |
| Germany 2021 | 1 flood, 12-15 Jul | 14-18 Jul (23 cells, 1.3 million near) | matched, right week |
| China 2020 | 5 floods | 4 Jul-7 Aug (359 cells, 25 million); 13-23 Aug (35 million) | 5 of 5, but with 163 events a match is near certain |
| Bangladesh 1988 | 2 floods, Jun-Sep | 25 Jun-15 Sep (161 cells, 8.8 million) | 2 of 2 |

Pakistan 2010 and Thailand 2011 are not downloaded yet.

## Before using this as the flood anchor (part 4 of 27b)
- **Match by place as well as date** (EM-DAT's affected provinces). I have not done this; it is my suggestion for the main weakness.
- One EM-DAT flood often covers many physical events; large countries match almost anything.
- Chaining makes some very long events: 0.6% last over 90 days (longest 1,083 days, Suriname).
- Flash floods are poorly represented by daily river flow; 24 EM-DAT floods without a start month are left out.
- Thresholds (100 m³/s, 3 days, 2 cells, 2 days, 7 days) are first choices; none was tuned or varied.

**To rerun on all 46 years:** `pixi run python experiments/flood_pipeline/run.py` (about 1.5 minutes per year; new years refit the level and recompute everything). Run it **before** `global_annual_stats.py glofas-days`, which deletes the raw files.

Files: `description.csv`, `matching.csv`, `country_year.csv` (physical events only). Code: `climate_risk/data/flood_events.py`, `experiments/flood_pipeline/run.py`.
