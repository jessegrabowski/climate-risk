# Damage model with local hazard covariates (task 27 Nov, part 2)

**Result: adding heavy rain and cyclone exposure clearly improves the damage model; dropping `co2` and the precipitation deviation costs nothing.** LOO (out-of-sample fit; higher is better): D2 minus D1 = **+100 ± 15**; D1 minus D0 = +0.6 ± 7.7.

- **D0:** as published (population density, GDP per capita, population, precipitation deviation, `co2`).
- **D1:** D0 without `co2` and precipitation deviation, plus the shared random-walk year effect.
- **D2:** D1 plus `rx5day` (wettest 5 days, population-weighted, relative to the country's own years) and `tc_share_34kt` (share of population under cyclone winds of at least 34 knots).

Same damage target, priors and 7,710 country-years (199 countries, 1981-2023) in all three. Slopes are per standard deviation of the covariate; 89% intervals.

| Term | D0 | D1 | D2 |
|---|---|---|---|
| ln population density | 0.24 (0.05 to 0.42) | 0.27 (0.08 to 0.44) | 0.13 (-0.02 to 0.31) |
| ln GDP per capita | 0.99 (0.83 to 1.16) | 0.98 (0.81 to 1.13) | 0.98 (0.84 to 1.13) |
| ln population | 0.93 (0.76 to 1.11) | 0.87 (0.70 to 1.04) | 1.25 (1.08 to 1.41) |
| precipitation deviation | 0.32 (0.22 to 0.42) | | |
| `co2` | -0.02 (-0.12 to 0.08) | | |
| `rx5day` | | | **0.56 (0.48 to 0.64)** |
| `tc_share_34kt` | | | **0.41 (0.32 to 0.48)** |
| spread of positive losses (sigma) | 2.16 | 2.15 | 2.03 |

Roughly, in a country-year with a recorded loss, one standard deviation more `rx5day` goes with a loss 1.7 times as large (1.6 to 1.9); 19 percentage points more population under cyclone winds with 1.5 times (1.4 to 1.6). The model's spread around these is wide (sigma 2.0 in logs: a typical miss is a factor of about 8).

## How unpriced events are handled
| Country-years | Count |
|---|---|
| Positive recorded loss | 1,667 |
| Disaster recorded, no loss figure (filled with 0) | 1,822 |
| No disaster recorded (filled with 0) | 4,221 |

- The data panel leaves a missing figure empty, but the published damage model fills it with 0. I kept that, as asked. Its code comment saying the data already arrive as 0 is out of date.
- The model has two separate parts: one chance of a positive figure (`psi`, the same 0.22 for every country-year), and the size of positive figures. **All slopes above come from the 1,667 priced country-years only.** The other 6,043 only set `psi`.
- So the zero-filling does not move the slopes, but it affects expected damage: `psi` is the chance of a *priced* loss. Of 3,489 country-years with a disaster, 52% have none, and those are treated like no damage. Expected losses are therefore likely too low.
- Whether an event gets priced is probably not random, so the slopes describe priced losses.
- Hazards here change only the size of a loss, not its chance.

## Checks
No divergences; largest r_hat 1.01; smallest effective sample 730; no Pareto k above 0.7. D0 rebuilt in `experiments/` gives the same log-probability as the library model. Library code unchanged. No future damage was projected.

Files: `slopes.csv`, `models.csv`, `loo.csv`, `rows.csv`. Code: `experiments/damage_hazard/fit.py`.
