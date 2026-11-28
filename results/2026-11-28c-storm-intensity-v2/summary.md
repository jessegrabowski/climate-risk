# Storm recording with better intensity measures (addendum 28 Nov c)

**Answer: most of the rise remains. Of a 1.88-fold rise (27c: 1.89) in listed storms per physical storm, 1.61-fold remains (89% interval 1.40 to 1.83), or 1.58-fold (1.35 to 1.81) with country effects.** The measures go with 15% (10 to 20) of the rise on a log scale, 12% (7 to 17) with country effects; 27c found 6% and 3%. Only about half of that is wind, rain and surge themselves.

## 1. Model with and without the new measures
Change 2015-23 / 1981-89 (median, 89% interval). 1,413 country-years, 3,677 physical storms, 1,624 recorded. "Flagged" uses satellite wind to 2017 and rescaled best-track (IBTrACS) wind from 2018.

| | As specified | With country effects | Flagged | Flagged, country effects |
|---|---|---|---|---|
| Without measures | 1.88 (1.65-2.13) | 1.74 (1.48-1.99) | as left | as left |
| With measures (what remains) | 1.61 (1.40-1.83) | 1.58 (1.35-1.81) | 1.64 (1.43-1.87) | 1.59 (1.36-1.82) |
| Share of rise: all five measures | 15% (10-20) | 12% (7-17) | 17% (13-23) | 15% (10-21) |
| Share: wind, rain and surge only | 7% (5-10) | 7% (4-11) | 11% (8-14) | 10% (6-14) |
| Storm / earthquake change, without | 1.68 (1.23-2.10) | 1.62 (1.20-2.01) | as left | as left |
| Storm / earthquake change, with | 1.44 (1.03-1.79) | 1.46 (1.08-1.82) | 1.46 (1.06-1.83) | 1.48 (1.09-1.84) |

- **Why 1.88 falls to 1.61:** the measured changes account for a factor of 1.09 (wind, rain, surge 1.04; duration and speed 1.04). Most of the rest arises because the income slope weakens (-0.15 to -0.10) once rain is in the model, so rising income moves the year curve less.
- **Duration works "backwards":** longer time near land goes with fewer listed storms, at a given rain total. A likely reason (not tested): the same rain spread over more days is weaker (the two correlate 0.69).
- Prediction improves clearly: LOO +96 ± 14; +40 ± 9 with country effects.

## 2. Slopes (per standard deviation; as specified / country effects)
| Satellite wind (14 m/s) | ln rain (0.78) | Surge (0.36 m) | ln hours (0.62) | Speed (3.4 m/s) |
|---|---|---|---|---|
| 0.32 (0.27-0.37) / 0.25 (0.19-0.30) | 0.37 (0.28-0.46) / 0.37 (0.27-0.47) | 0.01 (-0.04-0.05) / 0.00 (-0.06-0.07) | -0.36 (-0.44 to -0.28) / -0.18 (-0.29 to -0.07) | -0.08 (-0.18 to 0.00) / 0.02 (-0.09-0.12) |

## 3. Physical storms over time (per storm-country unless said; 89% intervals)
| Measure | 1981-89 | 1990s | 2000s | 2010s | 2020s* | Trend per decade |
|---|---|---|---|---|---|---|
| Satellite lifetime maximum, per storm (m/s) | 42.1 | 41.3 | 41.8 | 42.6 | 41.5 | 0.13 (-0.32 to 0.62) |
| Major share of hurricane-strength fixes | 46% | 47% | 51% | 50% | 49% | 1.2 points (0.2 to 2.4) |
| Satellite wind near country (m/s) | 36.8 | 37.0 | 38.1 | 38.8 | 37.7 | 0.70 (0.08 to 1.30) |
| Best-track wind near country (m/s) | 37.7 | 40.7 | 41.5 | 42.2 | 38.8 | 0.77 (0.06 to 1.52) |
| Rain along track (mm) | 198 | 203 | 212 | 217 | 224 | 7.4 (4.0 to 10.8) |
| Largest surge nearby (m) | 0.47 | 0.48 | 0.52 | 0.56 | 0.57 | 0.030 (0.020 to 0.040) |
| Hours within 300 km | 63 | 64 | 66 | 62 | 63 | -0.4 (-1.5 to 0.7) |
| Forward speed (m/s) | 6.35 | 6.29 | 6.47 | 6.57 | 6.55 | 0.07 (-0.03 to 0.15) |

*To 2024 for satellite and surge, 2025 otherwise.

## Sources and limits
- **Satellite wind:** NOAA NCEI ADT-HURSAT version 1, 1978-2024, doi:10.25921/n6va-0b18, files from `https://storage.googleapis.com/noaa-ncei-ipg/datasets/hursat/adt/history-files`. It is a **later release** of the method, not the 1979-2017 file of Kossin et al. (2020). About 3-hourly, over water only; NOAA advises against using it for single storms.
- 2024 files carry temporary IDs: 64 of 84 storms without a file were matched by path. 78% of 2024 cases have satellite wind; 2025 has none (the model ends 2023). Flagged version: satellite = 5.8 + 0.82 × best-track (3,428 cases, r = 0.83).
- **Surge:** GTSM-ERA5 daily maximum (doi:10.24381/cds.a6d42d60). ERA5 underestimates cyclone surge: use for change, not levels. Rain and surge trends also inherit changes in what ERA5 observed.
- Rain: ERA5 daily, downloaded again; summed over days near the country, wettest cell. One case (Philippines 2007) never had the storm centre within 300 km and has no measures.
- The physical storm set is still defined from best-track winds. Measures are averaged per country-year; recorded storms are not matched one by one. Up to 2 divergences per fit, largest r_hat 1.004.

Files: `changes.csv`, `slopes.csv`, `models.csv`, `loo.csv`, `intensity_by_period.csv`, `ibtracs_to_satellite.csv`, `storms_by_decade.csv`, `storm_trends.csv`. Code: `experiments/storm_intensity_v2/`, `experiments/recording_anchor/intensity_v2.py`.
