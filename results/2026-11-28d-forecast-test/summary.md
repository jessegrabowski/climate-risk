# Forecast test: fit 1990-2010, predict 2011-2023 (task 28 Nov d, part 1)

**Answer: yes, the local hazard measures predict held-out years better. Adding extreme rain (rx5day) clearly helps, and cyclone exposure helps further. The published set with CO2 does no better than using no climate terms, and clearly worse than rain.**

Hydrometeorological event counts, year-effect model with country effects. Train: 3,836 country-years, 4,915 events. Test: 2,474 country-years in 192 countries, 3,619 events (55 rows of countries without training years left out). Hazard covariates are the **observed** values of the test years, so this tests the link from weather to recorded events, not a weather forecast.

## Held-out score (year effect held at its 2010 value)
Log predictive density: higher is better. Differences are to (a), with standard errors treating rows / whole countries as independent.

| Model | Log density | Better than (a) by | SE rows / countries | Mean absolute error per country-year | Predicted events (observed 3,619) |
|---|---|---|---|---|---|
| (a) no climate terms | -3,064 | - | - | 0.993 | 3,998 |
| (b) + rx5day | -2,996 | 68 | 15 / 19 | 0.952 | 3,830 |
| (c) + rx5day + cyclone share | -2,964 | 100 | 15 / 20 | 0.940 | 3,813 |
| (d) published, with CO2 and precipitation deviation | -3,056 | 8 | 11 / 14 | 1.001 | 4,227 |

- (c) beats (b) by 32 (SE 6 / 8). (d) is worse than (b) by 60 (SE 16 / 21).
- Against (a), (c) is better in all 13 test years, (b) in 11 and (d) in 7. (c) beats (a) in 126 of 192 countries: a general gain, not a universal one.
- **Carrying the year effect forward as a random walk** instead: all scores fall by 12 to 15; gains over (a) are 71, 103 and 11. Same ranking.
- Every model predicts too many events, (d) by most (+17% against +5% for (c)).
- **CO2 itself is not isolated:** (d) differs from (a) by two terms. Its CO2 slope, 0.20 (-0.25 to 0.64), is not separated from the year effect.

## Six case countries, 2011-2023 totals (held; predicted mean with 89% interval)
| | Observed | (a) | (b) | (c) | (d) |
|---|---|---|---|---|---|
| LAO | 18 | 19 (10-29) | 19 (10-29) | 18 (9-28) | 21 (10-34) |
| NPL | 34 | 31 (19-44) | 28 (17-41) | 28 (17-41) | 31 (17-47) |
| CRI | 9 | 27 (16-39) | 22 (13-33) | 22 (13-34) | 22 (11-36) |
| BFA | 8 | 14 (7-24) | 16 (8-25) | 16 (8-25) | 17 (7-29) |
| ZMB | 10 | 17 (9-27) | 17 (8-27) | 17 (8-27) | 16 (6-27) |
| MAR | 8 | 20 (11-31) | 15 (7-24) | 15 (8-25) | 21 (10-34) |

Costa Rica is over-predicted by every model (observed below all intervals); Morocco by (a) and (d).

## Limits
- rx5day is scaled within each country using 1990-2010 only. Models (a) to (c) drop the published `precip_deviation`.
- One split in time; no other cut-off years were tried. Slopes: rx5day 0.50 (0.44-0.56) in (b); cyclone share 0.41 (0.34-0.49) in (c).
- No divergences; largest r_hat 1.024.

Files: `scores.csv`, `case_countries.csv`, `slopes.csv`, `rows.csv`. Code: `experiments/hazard_frequency/forecast.py`.
