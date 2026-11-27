# Warming emulator: country multipliers for a chosen level of warming (task 27 Nov b, part 5)

**Answer: the dial is built for 199 countries. In the middle country, warming of 2 °C goes with 4% more hydro events and 10% larger priced losses than the 1981-2023 conditions; 4 °C with 11% and 32%. Countries differ widely, and the rain step behind it is weak in many.** Illustrative only: income, population, reporting and the other covariates (including the precipitation anomaly) stay as observed.

## Focus countries
Multiplier (89% range: fitted-model uncertainty plus which climate model is right). Degrees are above 1850-1900.

| | Events, 2 °C | Events, 4 °C | Loss size, 2 °C | Loss size, 4 °C |
|---|---|---|---|---|
| Laos | 1.09 (1.00-1.14) | 1.25 (1.00-1.42) | 1.24 (1.00-1.41) | 1.83 (1.01-2.84) |
| Nepal | 1.05 (1.01-1.11) | 1.14 (1.02-1.32) | 1.21 (1.03-1.48) | 1.70 (1.08-3.06) |
| Bangladesh | 1.02 (1.00-1.06) | 1.06 (1.00-1.16) | 1.20 (1.00-1.62) | 1.66 (0.58-3.22) |
| India | 1.04 (1.00-1.06) | 1.10 (1.00-1.16)* | 1.88 (0.97-2.65) | 5.8 (0.9-13.1)* |
| China | 1.02 (1.01-1.03) | 1.05 (1.03-1.09) | 1.58 (1.23-2.18) | 3.54 (1.05-7.38) |
| Philippines | 1.01 (0.99-1.03) | 1.02 (0.97-1.05) | 1.14 (0.85-1.44) | 1.44 (0.65-2.82) |
| Burkina Faso | 1.09 (0.92-1.34) | 1.26 (0.78-2.22) | 1.20 (0.81-1.89) | 1.67 (0.57-5.64) |
| Zambia | 1.10 (1.03-1.24) | 1.30 (1.07-1.73) | 1.24 (1.06-1.60) | 1.80 (0.71-2.85) |
| Morocco | 0.95 (0.91-1.01) | 0.86 (0.77-1.02) | 0.89 (0.79-1.02) | 0.71 (0.57-1.04) |
| Costa Rica | 1.03 (0.90-1.11) | 1.08 (0.74-1.31) | 1.07 (0.76-1.28) | 1.20 (0.45-1.92) |

\* Rain goes beyond anything in the data.

**Read the two kinds differently.** In the frequency model a shift in rain adds roughly a number of events, so countries that already have many (China, India) get small ratios. In the damage model it multiplies the loss, so large shifts grow fast. Do not multiply the two: the damage target is a country's yearly loss when one is priced, not a loss per event. At 4 °C, 28 countries have damage multipliers above 2 (up to 10, Ethiopia); treat these as out of range.

## By scenario (each model's own temperatures; no CO2 conversion)
| Scenario | Warming 2041-60 | Warming 2081-2100 | Models | Middle country 2081-2100: events, loss |
|---|---|---|---|---|
| SSP1-2.6 | 1.9 °C | 1.9 °C | 21 | 1.03, 1.09 |
| SSP2-4.5 | 2.0 °C | 2.7 °C | 18 | 1.06, 1.17 |
| SSP3-7.0 | 2.1 °C | 3.5 °C | 15 | 1.09, 1.26 |
| SSP5-8.5 | 2.5 °C | 4.6 °C | 21 | 1.13, 1.38 |

## How good the steps are
- **Rain per degree** (150 model-scenario-period points per country): positive in 171 of 202 countries; in 89 even the lower tenth of models is positive, in 3 the upper tenth is negative. **Share of variance explained: median 0.18, below 0.1 in 65 countries** (Burkina Faso 0.01, China 0.66). Allowing an intercept barely helps (0.20).
- **Storms:** CLIMADA's Knutson 2020 frequency change per degree (matches CLIMADA within 0.03 percentage points); it mostly lowers the share of people reached. Median estimate in the table; 5th and 95th percentiles are in the files. Applying it up to 4 °C stretches projections made for 2 °C.
- **Temperature:** 23 models have a usable baseline, 21 enter the rain fit. No data for EC-Earth3, EC-Earth3-Veg, GFDL-CM4 and NorESM2-LM baselines, nor SSP runs of ACCESS-ESM1-5 and MPI-ESM1-2-HR, nor CanESM5 SSP2-4.5/3-7.0. HadCRUT5 puts 1995-2014 at 0.87 °C above 1850-1900.
- "Beyond observed" flags compare with the whole panel, not each country's own history: 2 countries (events) and 1 (loss) at 2 °C for rain; 8 and 6 at 4 °C; 7 to 9 for cyclone share.

Files: `multipliers_by_warming.csv` (1.5, 2, 3, 4 °C), `multipliers_by_scenario.csv`, `pattern_slopes.csv`, `warming_by_model.csv`, `warming_by_scenario.csv`, `overview.csv`, `missing_temperature.csv`. Code: `climate_risk/data/cmip6_tas.py` (tested), `experiments/emulator/`.
