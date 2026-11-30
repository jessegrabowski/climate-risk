# River flow in the frequency model (H4, queue Q3)

**Answer: yes, river flow adds something, mainly the year's largest daily flow. Adding it to the A0 model improves prediction of hydro counts by 21 (SE 6); the geophysical placebo gains nothing. Days above the 5-year level help less and add nothing once the largest flow is in.**

A0 = published covariates without CO2, precipitation anomaly and 5-day rain, shared year effect, country effects. River values are population-weighted over river pixels and scored within country. 7,591 country-years, 196 countries (119 rows without river values dropped). Slopes per within-country standard deviation, 89% intervals.

## Slopes of the river measures (each added alone)
| Counts (events) | Largest daily flow | Days above 5-year level |
|---|---|---|
| Hydro (9,515) | 0.21 (0.15 to 0.26) | 0.13 (0.08 to 0.18) |
| Flood (5,805) | 0.16 (0.10 to 0.21) | 0.12 (0.06 to 0.17) |
| Storm (3,710) | 0.19 (0.12 to 0.25) | 0.09 (0.03 to 0.15) |
| Geophysical, placebo (1,242) | -0.07 (-0.16 to 0.04) | -0.06 (-0.15 to 0.04) |

With both in: hydro largest flow 0.18 (0.12 to 0.25), days 0.04 (-0.02 to 0.10).

## Prediction: gain over A0 (leave-one-out, standard error)
| Counts | + days | + largest flow | + both |
|---|---|---|---|
| Hydro | 9 (4) | 21 (6) | 21 (6) |
| Flood | 5 (3) | 9 (4) | 10 (5) |
| Storm | 2 (2) | 10 (5) | 10 (5) |
| Placebo | -0.4 (1.0) | -0.8 (1.1) | -1.9 (1.2) |

## Rain slope shrinks, as expected
Hydro 5-day rain: 0.37 (0.32 to 0.42) in A0, 0.27 (0.22 to 0.33) with largest flow. Flow and rain move together (correlation 0.62), so they share one signal in part.

## Limits
- GloFAS flow is modelled from ERA5 weather, so it is not independent evidence of the rain link; it adds river routing and upstream rain.
- Storms gain as much as floods, so the measure is partly a general "wet year" signal, not only river flooding.
- "Largest flow" was preferred after seeing these results on the same data.
- The 5-year level uses 1980-2025, including later years than the one counted.
- Checks: hydro, flood and storm fits 0 divergences, geophysical 2-3; r_hat at most 1.026; 0-4 rows per fit with Pareto k above 0.7.

Files: `coefficients.csv`, `loo.csv`, `rows_and_correlations.csv`. Code: `experiments/hazard_frequency/river.py`.
