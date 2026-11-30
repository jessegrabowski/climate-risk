# Main specification (fixed 30 Nov; Q5 and Q6 refer to this)

Code: `experiments/main_spec/spec.py` is the single definition; `fits.py` fits it.

## Rows
7,591 country-years, 196 countries, 1981-2023: the published panel's rows with all covariates below (119 rows without river values dropped).

## Frequency: yearly count of hydrological disasters (storm, flood, wet mass movement) recorded in EM-DAT
- Zero-inflated negative binomial, softplus link, one hierarchical effect per country, one random-walk year effect shared by all countries (stands for changes in recording and other common trends).
- Priors: slopes Normal(0, 1); year-step scale HalfNormal(0.3); as in `experiments/hazard_frequency/model.py`.
- Controls: ln population density, ln GDP per capita and its square, ln population.

## Damage: yearly priced hydrological losses (thousand US$, inflation-adjusted)
- Hurdle log-normal as published, with country and year effects. Size of a loss: softplus of the linear part.
- Controls: ln population density, ln GDP per capita, ln population.
- Chance of a loss: see Q5 (`results/2026-11-30-unpriced-damage`).

## Hazards (both models)
| Name | Meaning | Scaling |
|---|---|---|
| `rx5day_popmean` | ERA5 wettest 5 days of the year, population-weighted | z-score within country |
| `tc_share_34kt` | share of people under cyclone winds of 34 knots or more (IBTrACS) | over all rows |
| `tc_rain_log` | log(1 + mm/100) of ERA5 rain near each storm's track, summed over the year's storms; 0 without a storm | over all rows |
| `q_annual_max_popmean` | GloFAS v5.0 largest daily river flow, population-weighted | z-score within country |

All covariates are then standardised over the rows used. **Not in it:** CO2, the published precipitation deviation, the yearly precipitation anomaly.

## Drought
Not in these counts. Its own model: chance that a drought is recorded as starting (`experiments/drought/model.py`, `results/2026-11-28d-drought`).

## Sampling
nutpie, 4 chains x 2,000 draws (1,000 tuning), seed 1, target acceptance 0.95; the main damage fit 0.99.

## Fitted models (not in git)
`data/idata/main_spec/frequency_main.nc`, `damage_main.nc`.
