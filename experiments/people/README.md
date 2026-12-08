# People series: deaths and affected people (experiment)

The damage model's structure (hurdle: chance of a recorded value x size of it), applied to two other EM-DAT series: **deaths** and **total
affected people**, summed over the same hydrometeorological events (flood, storm, wet mass movement) as the damage target. Experiment code
only; nothing in `climate_risk/` changes. EM-DAT is licensed: no EM-DAT-derived data or results are committed here.

## Pipeline

| Step | File | What it does |
|---|---|---|
| 1 | `panel.py` | Adds `deaths_hydro`, `injured_hydro`, `affected_hydro` to the main-spec panel, built with the same EM-DAT steps as `Total_Damage_Adjusted_hydro` (the damage target is reproduced exactly, difference 0). A series is null where no event reports it. Writes a parquet under `results/` (not committed). |
| 2 | `people_model.py`, `fit.py` | The two models and their global fits (`fit.py deaths\|affected [size\|chance]`; fits go to `data/idata/people/`). |
| 3 | `null_check.py` | Null-hazard check: simulate from the fit with the four hazard slopes set to 0, refit, compare the slopes with 0. |
| 4 | `record_check.py` | Simulated totals against recorded EM-DAT totals by country (2014-23 and 1981-2023). |
| 5 | `india.py`, `../drivers/decompose.py IND deaths\|affected` | India projections 2030/2045/2055 under SSP1/2/3/5, return-period table (10-500 years), graph, and the split of change into population, income, rain and cyclones. |

## Models

- **Chance part**: the dollar model's occurrence model, version b (a country-year is "yes" when the series is positive; blank counts as no).
  Logistic, country effects (zero-sum), random-walk year effect, the damage covariates `DAMAGE`.
- **Size part**: ln(value) of the "yes" rows, softplus location, same country and year effects and covariates, spread falling with the
  predicted size (`spread = sigma * exp(slope * (clip(mu) - centre))`).
  - Affected: target is affected **per million inhabitants** (a share of population; no cap, small tourist islands exceed 100%), skew-normal.
  - Deaths: target is deaths, normal (the log is only mildly right-skewed, 0.4).
- Only the units-dependent constants differ from the dollar size model (centre and range where the spread is read, location prior, starting
  values); see `CONFIG` in `people_model.py`.
- Projections: same delta method and SSP paths as the dollar curves (`experiments/fiscal/curves.py`); `india.py` swaps in the people fits. Affected
  people = per-million value x population of the year.

## Results so far (global fits converged: 0 divergences, max r_hat 1.0053, min bulk ESS 1022)

- Income lowers both the size and the chance of a recorded value (opposite sign to dollars); every hazard slope is positive.
- Null-hazard check: 5 of 8 hazard slopes pass the half-SD rule; the 3 misses are small (0.02-0.05 per SD, 3 datasets).
- Record check: 86-95% of countries with 10+ positive years have recorded totals inside the 5-95% simulated range. India is in the low tail
  (model above record) for 1981-2023.
- India, SSP2, 2055 vs 2023 expected annual figure: deaths x0.97, affected x0.72 (income cuts, rain and population raise).
- **Known problem**: India's affected-people levels are too high against the record (expected 56 m a year vs about 14 m recorded; the 500-year
  level exceeds the population). Use as relative change only until the tail is addressed.

## Not done

Injured series; deaths size model against a count model by LOO; a cap at the population for projections; other countries' projections.
