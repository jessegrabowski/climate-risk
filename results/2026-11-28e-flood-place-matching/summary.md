# Flood matching by place as well as date (task 28 Nov e)

**Answer: for the floods where EM-DAT names districts or provinces, 32% have a physical flood in that place at the right time, against 17% with dates moved a year: 15 points above chance (89% interval 13 to 17). Against swapped units it is 11 points (9 to 13). Place matching is much more selective than date matching (1.9 times chance instead of 1.3), but two thirds of these floods find no partner.**

## Rule
- Windows: the repo's `event_windows`: the GADM units EM-DAT codes the flood to, else the whole country.
- With units: dates overlap (7 days' slack) and a river cell of the physical flood lies in the units or within one cell (about 5 km). Country only: dates only.
- Placebos: dates moved a year back and forward; or each unit swapped for another unit of the same country and level among the five closest in area, not nested with the flood's own (20 draws).
- Intervals resample whole countries.

## Windows
5,590 floods (1980-2025): **3,560 with units**, 2,030 country only (including 95 with just a point). Only 3 floods before 2000 have units, so the place result is about 2000 onward. All 10,465 unit codes were found. 112 floods have no river cell in their units and count as unmatched. 614 cannot be swapped (no other unit left).

## Floods with units
| People near the physical flood | Matched | Dates moved | Gap (89%) | Matched, swappable floods | Units swapped | Gap (89%) |
|---|---|---|---|---|---|---|
| Any | 32% | 17% | 15 (13 to 17) | 29% | 18% | 11 (9 to 13) |
| 10,000+ | 29% | 15% | 14 (12 to 16) | 25% | 15% | 10 (8 to 12) |
| 100,000+ | 22% | 11% | 11 (9 to 12) | 19% | 11% | 8 (6 to 9) |

By date only, the same floods give 56% against 43% moved (gap 13).

| EM-DAT type (any people) | Floods | Matched | Dates moved | Units swapped (swappable floods: matched) |
|---|---|---|---|---|
| Riverine | 1,860 | 35% | 18% | 20% (32%) |
| General | 1,059 | 34% | 19% | 19% (30%) |
| Flash | 606 | 20% | 11% | 11% (19%) |
| Coastal (few) | 35 | 37% | 14% | 24% (38%) |

## Country-only floods (date rule)
| People near | Matched | Dates moved | Gap (89%) |
|---|---|---|---|
| Any | 56% | 44% | 13 (10 to 15) |
| 10,000+ | 51% | 39% | 12 (10 to 14) |
| 100,000+ | 41% | 31% | 10 (8 to 12) |

## Worked examples
| | EM-DAT floods (with units) | Matched by date | Matched by this rule | Physical floods: by date / in the window |
|---|---|---|---|---|
| Pakistan 2010 | 4 (3) | 2 | 2 | 8 / 8 |
| Thailand 2011 | 2 (2) | 2 | 2 | 39 / 29 |
| Pakistan 2022 | 1 (0) | 1 | 1 | 35 / 35 |
| Germany 2021 | 1 (1) | 1 | 1 | 4 / 4 |
| China 2020 | 5 (5) | 5 | 2 | 157 / 49 |
| Bangladesh 1988 | 2 (0) | 2 | 2 | 22 / 22 |

China 2020 shows the difference: date matching found all five, place matching two (swapped units: 1.2 of 4 on average).

## Limits
- Only EM-DAT's own units are used; the repo's Geo-Disasters units (which could place 1990s floods) are not.
- River cells need a 5-year flow of at least 100 m³/s, so floods on small streams and flash floods can be missed.
- Whether an unmatched flood is a model miss, a wrong date or a wrong unit is not separated.
- Swapped units are often neighbours of the real ones, which makes that placebo strict.

Files: `matching.csv`, `windows.csv`. Code: `experiments/flood_pipeline/place_match.py` (run after `run.py`; the first run reads GADM for 173 country codes, about 5 minutes). Per-flood matches stay in `data/processed/flood/`.
