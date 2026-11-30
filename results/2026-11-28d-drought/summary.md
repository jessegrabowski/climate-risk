# Do drought hazards predict recorded droughts? (task 28 Nov d, part 3)

**Answer: yes. With this year's rain and soil-moisture measures 1 standard deviation drier than the country's usual (last year as usual), the chance that EM-DAT records a drought starting is 2.1 times as high (89% interval 1.9 to 2.2). The model with the measures also predicts left-out country-years much better (+138, SE 18). The earthquake placebo gains nothing.**

Outcome: a drought recorded as starting in the country-year (yes/no), 1981-2023. 8,170 country-years, 190 countries, 603 drought country-years. 516 rows of 12 small states and territories lack a hazard and are left out (7 drought country-years). Logistic model with country effects and a shared year effect.

Hazards, each z-scored within country: lowest 3-month and 12-month standardized rain index of the year (SPI-3, SPI-12; ERA5), lowest soil-moisture anomaly (ERA5-Land, top layer), and last year's lowest SPI-12. `pet_annual` is not used.

## How much
| Population-weighted version | Chance of a recorded start | Ratio to usual (89%) |
|---|---|---|
| All measures at usual values | 6.2% | 1 |
| This year's three 1 sd drier | - | 2.07 (1.92-2.21) |
| All four 1 sd drier, last year included | 9.6% | 1.54 (1.43-1.68) |

Area weighting gives almost the same: 2.05 and 1.54. The first of these ratios was added to the task's list because last year's measure pulls the other way.

## Slopes (change in log-odds per 1 sd; negative means drier goes with more droughts)
| Measure | Population-weighted | Area-weighted |
|---|---|---|
| SPI-3 | -0.16 (-0.29 to -0.04) | -0.11 (-0.24 to 0.02) |
| SPI-12 | -0.56 (-0.68 to -0.45) | -0.58 (-0.70 to -0.46) |
| Soil moisture | -0.23 (-0.34 to -0.11) | -0.26 (-0.38 to -0.13) |
| Last year's SPI-12 | 0.40 (0.32 to 0.49) | 0.39 (0.31 to 0.48) |

- **Do not read single slopes on their own.** This year's three measures move together (correlations 0.54 to 0.75), so their shares are unstable.
- **Last year:** a dry previous year goes with fewer new starts. One possible reason, not tested, is that a long drought is entered once, in its first year.

## Better than no hazard terms? (leave-one-out score, higher is better)
| Outcome | Population-weighted | Area-weighted |
|---|---|---|
| Drought | +138 (SE 18) | +139 (SE 18) |
| Earthquake (placebo) | -1.6 (SE 2.3) | -2.9 (SE 1.4) |

Ranking years with a record above years without one (in-sample, 0.5 is chance): 0.855 without hazards, 0.888 with. Country and year already do most of the ranking.

## Placebo: nearly, not perfectly, clean
No single earthquake slope excludes zero. But this year's three together give a ratio of 1.07 (1.01-1.14) with population weights, against 1.03 (0.96-1.09) with area weights. It is far smaller than for droughts and does not improve prediction.

## Burkina Faso, Zambia, Morocco (population-weighted; average yearly chance)
| | Recorded drought years | In those years, without / with hazards | In other years, without / with | Predicted total with hazards |
|---|---|---|---|---|
| BFA | 9 | 20% / 23% | 19% / 18% | 8.2 |
| ZMB | 6 | 12% / 20% | 13% / 12% | 5.5 |
| MAR | 1 | 4.7% / 5.2% | 3.0% / 2.9% | 1.3 |

The hazards help most in Zambia, a little in Burkina Faso, and Morocco has one record. Totals come close automatically because each country has its own effect; they are not a test.

## Limits
- Not a forecast test: the score leaves out single rows, and the indices and country z-scores use all years.
- EM-DAT records say what was entered, not how often drought physically happens.
- Fit checks: drought models 0 divergences, r_hat at most 1.004. Earthquake models 4 to 6 divergences (r_hat at most 1.010); the one without hazards has 2 rows where the leave-one-out estimate is unreliable.

Files: `rows.csv`, `slopes.csv`, `effects.csv`, `loo.csv`, `models.csv`, `case_countries.csv`, `hazard_correlations.csv`. Run: `experiments/drought/` `download.py precip`, `download.py soil`, `hazards.py`, `model.py`.
