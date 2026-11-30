# Flood event pipeline on all 46 river-flow years (task 28 Nov d, part 4)

**Answer: the pipeline works and finds the large floods checked, but matching by country and date alone is still weak with all years. EM-DAT floods have a physical partner 56% of the time, against 43% when their dates are moved by a year. Only that 13-point gap is evidence of real matching (12 points on 28 years).** The 5-year level is now fitted on 1980-2025. No intervals are computed for these shares.

## Rule (unchanged)
- **River cell:** 0.05-degree GloFAS v5.0 cell with a 5-year return level of at least 100 m³/s (657,884 cells, 179 countries). Gumbel fit by L-moments on annual maxima.
- **Cell episode:** flow above that level on at least 3 days in a row (runs continuing over New Year are joined).
- **Event:** episodes of one country, at most 2 cells apart, with at most 2 quiet days between; links chain. Tested in `tests/data/test_flood_events.py`.
- **People near:** GHS-POP within one cell (about 5 km) of the event's cells, same country.
- **Match:** same country, dates overlapping with 7 days' slack either side.

## What it finds
106,244 events (39,032 with 10,000+ people near; 15,813 with 100,000+). Median 4 days and 7 cells. Per country-year: median 1, mean 13; 42% of country-years have none. Russia, Canada, Brazil, the United States and China have the most.

| Events per year | 1980-89 | 1990-99 | 2000-09 | 2010-19 | 2020-25 |
|---|---|---|---|---|---|
| All | 2,650 | 2,491 | 1,833 | 2,157 | 2,490 |
| 10,000+ people near | 1,012 | 922 | 635 | 784 | 917 |

## Matching to EM-DAT floods (5,590 floods in covered dates)
| Events counted | EM-DAT floods matched | Same, dates moved a year | Physical events matched | Same, dates moved |
|---|---|---|---|---|
| All | 56% | 43% | 31% of 106,244 | 23% |
| 10,000+ people near | 50% | 38% | 40% of 39,032 | 28% |
| 100,000+ people near | 39% | 29% | 48% of 15,813 | 35% |

| EM-DAT type (all events) | Floods | Matched | Dates moved |
|---|---|---|---|
| Riverine | 2,625 | 59% | 44% |
| General | 1,980 | 58% | 47% |
| Flash | 904 | 45% | 34% |
| Coastal (few) | 81 | 51% | 33% |

## Worked examples
| | EM-DAT | Largest physical events | Result |
|---|---|---|---|
| Pakistan 2010 | 4 floods (Feb, Jun, two in late Jul to early Aug) | 27 Jul-26 Aug (522 cells, 23 million near) | 2 of 4; 8 events |
| Thailand 2011 | 2 floods, 23 Mar-5 Apr and 5 Aug-4 Jan | 11 Sep-16 Nov (190 cells, 12 million near) | 2 of 2; 39 events |
| Pakistan 2022 | 1 flood, 14 Jun-14 Sep | 21-24 Jul (2.2 million); 18 Aug-6 Sep (235 cells, 2.1 million) | matched; 35 events |
| Germany 2021 | 1 flood, 12-15 Jul | 15-19 Jul (3.2 million); 14-18 Jul (1.3 million) | matched, right week |
| China 2020 | 5 floods | 13-23 Aug (773 cells, 40 million); 5 Jul-8 Aug (24 million) | 5 of 5, but with 180 events a match is near certain |
| Bangladesh 1988 | 2 floods, Jun-Sep | 25 Jun-14 Sep (165 cells, 9.0 million) | 2 of 2 |

## Before using this as the flood anchor (part 4 of 27b)
- **Match by place as well as date** (task 28e). Not done yet.
- One EM-DAT flood often covers many physical events; large countries match almost anything.
- **Chaining makes some very long events, worse with more years:** 736 (0.7%) last over 90 days and 11 over a year. The longest is 1,919 days (United States, May 1984 to August 1989; before, 1,083 days). The cause has not been examined.
- Flash floods are poorly represented by daily river flow; 24 EM-DAT floods without a start month are left out.
- Thresholds (100 m³/s, 3 days, 2 cells, 2 days, 7 days) are first choices; none was tuned or varied.

**To rerun:** `pixi run python experiments/flood_pipeline/run.py` (the 46-year run took 46 minutes). It needs the raw daily GloFAS files, so keep them.

Files: `description.csv`, `matching.csv`, `country_year.csv` (physical events only). Code: `climate_risk/data/flood_events.py`, `experiments/flood_pipeline/run.py`.
