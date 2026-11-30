# One main model for disaster counts and damages (queue Q4)

**Answer: the main model predicts clearly better than both the published model and A0, for counts and for damages, also on held-out years, and the geophysical placebo is clean. It has four weather and river measures; each model is listed in `spec.md`. It still over-predicts some countries (Costa Rica most).**

7,591 country-years, 196 countries, 9,515 events. Slopes per standard deviation, 89% intervals. "Gain" is the leave-one-out score difference (standard error); higher is better.

## Slopes of the main model
| Measure | Event counts | Size of priced losses | Count placebo (geophysical) |
|---|---|---|---|
| Wettest 5 days | 0.29 (0.25 to 0.35) | 0.39 (0.29 to 0.49) | -0.07 (-0.17 to 0.03) |
| People under cyclone winds | 0.22 (0.16 to 0.28) | 0.24 (0.15 to 0.33) | -0.09 (-0.23 to 0.04) |
| Rain along storm tracks | 0.59 (0.50 to 0.68) | 0.37 (0.28 to 0.48) | -0.03 (-0.16 to 0.11) |
| Largest river flow | 0.20 (0.15 to 0.25) | 0.22 (0.13 to 0.33) | -0.05 (-0.15 to 0.05) |

Controls, counts: density 0.22 (0.04 to 0.41), GDP 1.08 (0.31 to 1.86), GDP squared -1.17 (-1.94 to -0.35), population 2.00 (1.81 to 2.19). Controls, damages: density 0.14 (-0.00 to 0.30), GDP 0.99 (0.85 to 1.13), population 1.07 (0.92 to 1.24).

## Gain over other models (same rows)
| Comparison | Counts | Damages |
|---|---|---|
| Main over published (with CO2) | 310 (31) | 114 (16) |
| Main over A0 | 86 (20) | 37 (9) |
| A0 over published | 224 (21) | 77 (13) |
| Storm-track rain, added last | 34 (10) | 10 (5) |
| Placebo: main over A0 | 1.3 (2.0) | - |

For damages, A0 means year effect, precipitation anomaly and wettest 5 days.

## Held-out years: fit 1990-2010, predict 2011-2023
2,435 country-years, 3,613 events; observed weather in the predicted years; year effect held at 2010. Standard errors count whole countries.

| Model | Log score | Better than no climate terms | Better than rain + cyclone share | Predicted events |
|---|---|---|---|---|
| No climate terms | -3,049 | - | -103 (20) | 4,010 |
| Published (CO2, precipitation deviation) | -3,040 | 9 (14) | -95 (23) | 4,236 |
| Rain + cyclone share | -2,946 | 103 (20) | - | 3,820 |
| **Main** | **-2,901** | **148 (21)** | **45 (10)** | **3,726** |

Case countries, observed / main prediction (89%): Laos 18 / 17 (9-27); Nepal 34 / 28 (17-40); Costa Rica 9 / 23 (13-35); Burkina Faso 8 / 16 (8-26); Zambia 10 / 17 (9-27); Morocco 8 / 15 (8-25).

## Limits
- River flow was chosen in Q3 using all years, including the held-out ones, so its part of the forecast gain is somewhat flattering. The storm-rain form was fixed before fitting.
- River flow and the rain measures partly come from the same ERA5 weather.
- Storm-track rain and cyclone share overlap (correlation 0.47): the cyclone slope halves when storm rain enters (0.41 to 0.22).
- Storm-track rain covers storms with 17.5 m/s winds over the country only.
- Checks: no divergences in the main fits (damage after sampling with smaller steps; the first run had 16, with the same slopes). Placebo with A0 had 3. r_hat at most 1.013.

Files: `spec.md`, `models.csv`, `slopes.csv`, `loo.csv`, `rows.csv`, `forecast_*.csv`. Code: `experiments/main_spec/`.
