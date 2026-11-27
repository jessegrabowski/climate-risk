# Earthquake anchor (task 27 Nov b, part 1)

**Answer: the physical record is built and looks stable enough to use. EM-DAT lists 332 of its 882 earthquake-country cases (38%), rising from 31% in 1981-89 to 48% in 2020-25.**

**Physical record:** USGS ComCat via the FDSN event service, magnitude 6.0 or more, no deeper than 70 km, 1981-2025 (5,159 quakes; exact address in `climate_risk/data/usgs.py`). 852 had at least 100,000 people within 50 km (GHS-POP). A quake counts for the country with most of those people, and for any other with 100,000 of its own: 882 cases, 70 countries.

| Years | Quakes per year, world | Magnitude 7+ | Physical cases | Listed in EM-DAT | Share | EM-DAT earthquakes, all |
|---|---|---|---|---|---|---|
| 1981-89 | 99 | 77 | 133 | 41 | 31% | 156 |
| 1990-99 | 120 | 111 | 224 | 78 | 35% | 264 |
| 2000-09 | 128 | 108 | 184 | 72 | 39% | 284 |
| 2010-19 | 118 | 118 | 227 | 86 | 38% | 259 |
| 2020-25 | 102 | 66 | 114 | 55 | 48% | 150 |

**Catalogue stability:** counts of magnitude 6+ move between about 100 and 130 a year with no steady drift. Reported, not corrected. Whether the movement is natural or from measurement changes was not tested.

**Matching:** same country, start date within 3 days, one to one. 781 of 1,113 EM-DAT earthquakes have no partner:

| Reason (first that applies) | Rows | of which EM-DAT magnitude under 6 | of which 100+ deaths |
|---|---|---|---|
| No catalogue quake with this country's people within 50 km | 589 | 437 | 26 |
| Catalogue quake there, under 100,000 people within 50 km | 172 | 10 | 22 |
| Counted for a neighbouring country | 17 | 0 | 2 |
| Partner already taken by another EM-DAT row | 3 | 1 | 0 |

## Limits
- **The 100,000-person, 50 km, magnitude-6 rule misses many damaging quakes:** 50 EM-DAT quakes with 100 or more deaths have no partner. Large quakes harm people well beyond 50 km of the epicentre. The thresholds are the task's; no others were tried.
- The share listed is not a pure recording rate: many physical cases do no recordable harm.
- Population before 1990 uses the 1990 grid. Countries are assigned on a 0.05-degree grid, so border cells are approximate.

Files: `by_decade.csv`, `matching.csv`, `unmatched_reasons.csv`. Code: `climate_risk/data/usgs.py` (tested), `experiments/recording_anchor/earthquakes.py`.
