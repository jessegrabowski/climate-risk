# Recording curves for storms and earthquakes (task 27 Nov b, part 2)

**Answer: they do not appear to move together, but this depends on how earthquakes are counted.** Storms listed per physical storm nearly doubled between 1981-89 and 2015-23. For earthquakes, matched event by event, no clear change.

Model: recorded ~ Poisson(physical events x detection); log detection = hazard intercept + yearly random walk + income (ln GDP per capita) + people exposed per event. Country-years with a physical event, 1981-2023: storms 3,677 physical, 1,624 recorded; earthquakes 786 and 301.

**Change in detection, 2015-23 divided by 1981-89** (median, 89% interval; 1 = no change):

| Version | Storms | Earthquakes | Storm change / earthquake change |
|---|---|---|---|
| Separate curves (as specified) | 1.88 (1.65 to 2.14) | 1.11 (0.90 to 1.44) | **1.68 (1.21 to 2.10)** |
| Separate, with country effects | 1.74 (1.50 to 2.00) | 1.06 (0.89 to 1.36) | 1.62 (1.18 to 2.01) |
| Shared curve + deviations | 1.89 (1.65 to 2.13) | 1.31 (0.97 to 1.68) | 1.45 (1.01 to 1.88) |
| Earthquakes = all EM-DAT quakes, matched or not | 1.88 (1.65 to 2.14) | 1.60 (1.25 to 2.02) | 1.18 (0.86 to 1.50) |

**LOO cannot separate the versions** (difference from separate curves): shared + deviations 0.0 ± 0.8; one common curve -1.3 ± 3.0. With few earthquakes, a common curve is not ruled out by prediction, even though the separate estimates differ.

![Recording curves](recording_curves.png)

- Storm detection was about half the recent level in 1981 (0.51, 0.42 to 0.61), and level from about 2007.
- Earthquake detection in 1981: 0.90 (0.60 to 1.08).
- Higher income goes with fewer listed storms per physical storm (-0.15, -0.18 to -0.12); no clear effect for earthquakes (-0.05, -0.12 to 0.03). More people exposed raises both (storms 0.09, earthquakes 0.30; per unit of log).

## Limits
- "Detection" mixes the chance a physical event does recordable harm with the chance the harm is recorded. Part 3 tries to separate them.
- The two hazards are counted differently: earthquakes are matched by date, storms only by country-year count. The last table row shows how much the counting choice can matter.
- As specified, there are no country effects; adding them predicts much better (LOO +154 ± 16) but leaves the curves similar.
- 450 storm and 36 earthquake country-years lack GDP and were left out (746 and 55 physical events).
- Walk step scale HalfNormal(0.3), deviations HalfNormal(0.1); other priors were not tried. One divergence in each of two comparison fits; largest r_hat 1.01.

Files: `curves.csv`, `changes.csv`, `slopes.csv`, `models.csv`, `loo.csv`, `rows.csv`. Code: `experiments/recording_anchor/curves.py`.
