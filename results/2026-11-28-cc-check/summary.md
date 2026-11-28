# Clausius-Clapeyron check of the CMIP6 rainfall response (task 28 Nov)

**Answer: mostly no. In the middle country, the wettest 5 days of the year rise about 3% per degree of local warming, less than half of 7%. Only 34 of 202 countries are near 7% (5 to 9), 6 are well above, and 162 are below 5, 29 of them falling. Local warming explains rainfall changes no better than global warming does.**

21 CMIP6 models, 4 scenarios, 2 periods against 1995-2014; rainfall and temperature from the same model and member, both population-weighted. "% per degree" compounds. Figures are each country's median across model runs; ranges are 10-90%.

| Median % per degree | Countries (local) | Share of people (local) | Countries (global) | Share of people (global) |
|---|---|---|---|---|
| Below 0 | 29 | 3% | 30 | 3% |
| 0 to 5 | 133 | 64% | 129 | 43% |
| Near 7 (5 to 9) | 34 | 31% | 36 | 52% |
| Above 9 | 6 | 2% | 7 | 2% |

- **Ranges are wide.** For 156 countries the 10-90% range includes 7; for 46 it lies wholly below; for none wholly above.
- **Middle country:** local 3.0 (typical range -2.9 to 10.0); global 3.4 (-3.2 to 9.9). Populated land warms about 1.06 times the global mean in the middle country.

## Where (local warming)
- **Well above:** Chad 11.8, Sudan 10.7, Djibouti 9.7, Niger 9.1, Yemen 9.0, Kiribati 18.0. All ranges but Kiribati's include falls.
- **Near 7:** mainly central and eastern Africa, South Asia (India 5.7, Pakistan 7.2, Nepal 5.9), the Arabian peninsula, Myanmar and Malaysia.
- **Falling:** the Caribbean, North Africa and parts of the Mediterranean (Morocco -4.9, Spain -0.1), Chile, Senegal, Gambia, Cabo Verde.
- **0 to 5:** most others, including China 4.7, the United States 3.2, Russia 2.3, Brazil 3.2.

## Case countries and Southeast Asia
| | Per degree local (10-90%) | Per degree global (10-90%) | R² local | R² global |
|---|---|---|---|---|
| Laos | 4.3 (0.1 to 9.6) | 4.8 (0.0 to 10.7) | 0.25 | 0.29 |
| Nepal | 5.9 (-1.2 to 12.3) | 6.6 (-1.4 to 13.4) | 0.49 | 0.54 |
| Costa Rica | 2.8 (-10.8 to 13.6) | 2.6 (-9.6 to 13.4) | 0.01 | 0.01 |
| Burkina Faso | 5.6 (-3.9 to 23.1) | 7.1 (-4.5 to 21.4) | -0.10 | 0.01 |
| Zambia | 2.9 (-1.2 to 7.3) | 3.4 (-1.3 to 7.2) | 0.33 | 0.42 |
| Morocco | -4.9 (-9.9 to 3.6) | -5.3 (-11.5 to 4.4) | 0.26 | 0.30 |
| Myanmar | 5.2 (-1.9 to 12.6) | 5.4 (-1.8 to 11.5) | 0.39 | 0.44 |
| Malaysia | 5.6 (-1.1 to 11.3) | 4.8 (-0.9 to 10.5) | 0.39 | 0.37 |
| Vietnam | 4.6 (-0.3 to 9.1) | 4.6 (-0.4 to 8.5) | 0.51 | 0.46 |
| Philippines | 3.5 (-1.8 to 9.8) | 3.0 (-1.8 to 8.1) | 0.31 | 0.32 |
| Indonesia | 3.3 (-0.2 to 6.9) | 3.1 (-0.2 to 6.0) | 0.45 | 0.47 |
| Cambodia | 2.8 (-3.5 to 9.5) | 2.6 (-3.6 to 8.1) | 0.11 | 0.14 |
| Timor-Leste | 2.8 (-5.1 to 12.3) | 2.3 (-4.8 to 10.9) | 0.03 | 0.05 |
| Thailand | 1.8 (-2.7 to 10.7) | 2.1 (-2.5 to 8.0) | 0.03 | 0.10 |

## Local or global warming?
Share of variance explained (straight line through zero, median country): **local 0.14, global 0.18**; with an intercept 0.15 and 0.20. Local is better in 54 of 202 countries; below 0.1 in 76 countries (global: 65). R² below zero means worse than the country's average.

## Limits
- The 7% rule concerns how much water air can hold and fits short extremes best. A 5-day total averaged over a country's populated cells is a looser test.
- The shortfall points to other influences (for example circulation or moisture supply); this check does not test which.
- Coarse model temperatures are interpolated to the 0.25 degree grid. Ratios leave out runs with under 0.5 degree of warming (777 of 30,300 local, 404 global); R² uses all.

Files: `countries.csv`, `focus.csv`, `classes_local.csv`, `classes_global.csv`, `cc_map.png`. Code: `experiments/cc_check/cc_check.py`, `annual_field` and `read_annual_field` in `climate_risk/data/cmip6_tas.py` (the first is tested).
