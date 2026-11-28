# How usable is EM-DAT's record of droughts, heat and wildfires? (task 28 Nov b)

**Answer: none of the three is complete enough to read as a physical frequency, and heat and wildfire are not fit for a global frequency model as they stand. Drought could carry a rough "was a drought recorded in this country-year" model, without timing or duration.**

| 1981-2025 | Events | Countries | Country-years with one (of 9,090) | Countries with 5+ | Top 10 countries' share | Deaths / affected / damage recorded | Start and end: day; month | Verdict |
|---|---|---|---|---|---|---|---|---|
| Drought | 645 | 137 | 630 (7%) | 51 | 27% | 8% / 72% / 30% | 3%; 44% | Rough occurrence only |
| Heat wave | 353 | 69 | 339 (4%) | 29 | 41% | 90% / 19% / 6% | 50%; 100% | No: breaks in coverage |
| Wildfire | 480 | 77 | 360 (4%) | 20 | 61% | 48% / 70% / 37% | 72%; 99% | No globally: too concentrated |
| Cold wave | 289 | 64 | 253 (3%) | 20 | 48% | 82% / 31% / 11% | 51%; 99% | No: nearly stops after 2019 |
| *Flood* | 5,509 | 178 | 2,835 (31%) | 135 | 32% | 73% / 88% / 32% | 89%; 100% | comparison |
| *Storm* | 4,082 | 174 | 1,849 (20%) | 117 | 53% | 74% / 70% / 52% | 96%; 100% | comparison |

## Events per period, world
| | 1981-89 (9 yr) | 1990-99 | 2000-09 | 2010-19 | 2020-25 (6 yr) |
|---|---|---|---|---|---|
| Drought | 94 | 127 | 172 | 167 | 85 |
| Heat wave | 11 | 32 | 80 | 61 | 169 |
| Cold wave | 18 | 57 | 94 | 113 | 7 |
| Wildfire | 42 | 99 | 137 | 95 | 107 |
| Flood | 443 | 842 | 1,678 | 1,523 | 1,023 |
| Storm | 472 | 882 | 990 | 966 | 772 |

By region, 1981-2025 (Africa / Americas / Asia / Europe / Oceania): drought 283 / 148 / 142 / 43 / 29; heat 9 / 26 / 94 / 216 / 8; wildfire 37 / 204 / 73 / 128 / 38.

## What decides it
- **Heat:** 61% of events are European. Europe has 135 of the 169 events in 2020-25, with 31 to 34 countries entered in each of 2022-2025. That looks like a change in how heat deaths are entered (our reading; not checked against EM-DAT's documentation), not weather alone. Africa has 9 events in 45 years.
- **Cold:** 113 events in 2010-19, 7 in 2020-25. Cause not known.
- **Wildfire:** the United States alone has 21%. Africa has 37 events and Asia 73.
- **Drought:** spread widest, but only 19 of 645 events have both days (median length 274 days). 284 have both months: median 7 months, 10-90% range 1 to 20. Month coverage rose from 9% (1981-89) to about 70-80% since 2010. One entry can span several years and is counted in its start year.

## Case countries and Southeast Asia (events 1981-2025)
| | LAO | NPL | CRI | BFA | ZMB | MAR | `sea` (9 countries) |
|---|---|---|---|---|---|---|---|
| Drought | 4 | 3 | 4 | 9 | 7 | 1 | 48 |
| Heat wave | 1 | 0 | 0 | 0 | 0 | 2 | 7 (6 countries) |
| Cold wave | 0 | 7 | 0 | 0 | 0 | 5 | 2 (1) |
| Wildfire | 0 | 3 | 1 | 0 | 0 | 0 | 19 (6) |
| Flood | 27 | 56 | 28 | 23 | 25 | 25 | 793 |
| Storm | 14 | 9 | 16 | 0 | 0 | 4 | 576 |

All six have at least one drought. Heat: only Laos and Morocco. Wildfire: only Nepal and Costa Rica.

## Top 10 countries
- **Heat waves:** India 26, United States 19, Japan 17, Pakistan 17, Belgium 12, France 12, Romania 12, Spain 10, United Kingdom 10, Italy 10.
- **Wildfires:** United States 103, Australia 34, Canada 26, Russia 24, Chile 22, Spain 22, Greece 19, Portugal 17, France 15, Indonesia 11.

## Notes
- Panel filter: events from 1981, no severity threshold, the 202 countries with World Bank data (311 events elsewhere left out, 211 of them storms). 2026 left out.
- "Recorded" means a figure above zero. Heat wave and cold wave are subtypes of extreme temperature; the rest ("severe winter conditions", 77 events) is in the CSVs.
- An empty country-year may mean no event or no record; this inventory cannot tell them apart.

Files: `by_region.csv`, `by_region_period.csv`, `by_subtype.csv`, `places.csv`, `places_period.csv`, `top_countries.csv`, `drought_duration.csv`, `thinness.csv`, `events_outside_panel.csv`. Code: `experiments/climatological_inventory/inventory.py`.
