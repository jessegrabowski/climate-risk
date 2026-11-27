# Why is the rainfall placebo negative? (task 27 Nov, part 1)

**Verdict: dry mass movements do not explain it.** There are too few of them, they show no link with heavy rain at country level, and removing them leaves the slope where it was.

The placebo asks whether heavy rain (`rx5day`) "predicts" geophysical events, which it should not. Slopes are per within-country standard deviation of `rx5day`, with 89% intervals.

| Geophysical events counted | Country model: events | Slope (interval) | Chance below 0 | LOO gain from rain | District model (`sea`): events | Slope (interval) |
|---|---|---|---|---|---|---|
| (a) all | 1,243 | -0.11 (-0.21 to -0.02) | 0.97 | 1.2 ± 1.8 | 203 | -0.19 (-0.37 to -0.02) |
| (b) without dry mass movements | 1,210 | -0.12 (-0.22 to -0.02) | 0.98 | 0.8 ± 2.0 | 200 | -0.19 (-0.37 to -0.03) |
| (c) earthquakes only | 1,011 | -0.08 (-0.18 to 0.03) | 0.89 | -0.4 ± 1.3 | 142 | -0.24 (-0.44 to -0.01) |

- Country model: 7,710 country-years. District model: M4 of 26 Nov, 1990-2023; its LOO against a no-rain version was not run.
- Sampler warnings (divergences) in (a), (b), (c): country 7, 6, 14 of 8,000 draws; district 0, 1, 0 of 4,000. Largest r_hat 1.016.

**Dry against wet mass movements** (country model rows, 1981-2023):

| | Dry (counted as geophysical) | Wet (counted as hydro) |
|---|---|---|
| Events; countries | 33; 20 | 677; 81 |
| Per year: average (range) | 0.8 (0 to 4) | 15.7 (4 to 32) |
| Correlation with `rx5day`, country-years | 0.005 | 0.04 |
| Correlation of yearly world totals with average `rx5day` | -0.29 | 0.31 |
| Average `rx5day` score in years with an event (89%) | 0.05 (-0.17 to 0.33) | 0.13 (0.07 to 0.20) |

- If wet years turned dry movements into wet ones, dry ones should fall in drier-than-usual years. Their average score is 0.05, and the interval is wide on both sides of zero.
- The -0.29 for yearly totals rests on 33 events, and both series may drift over time; it is not evidence of switching.
- Earthquakes cannot be reclassified because of rain, yet the district slope stays negative and the country one stays mostly negative.

**What remains open.** The cause was not found. Chance is possible: the intervals end close to zero, and the three versions share most of their events, so they are not separate confirmations. A third factor that moves with local rainfall over time is also possible; none was tested. For scale, rain adds nothing to out-of-sample fit in the country placebo (table), against 69 ± 12 for floods, storms and wet mass movements (slope 0.36, 0.32 to 0.41).

Files: `country_placebo.csv`, `mass_movements.csv`, `mass_movements_by_year.csv`; district fits in `results/2026-11-26-spatial-hazard-v2/M4_placebo*.json`. Code: `experiments/hazard_frequency/placebo.py`, `experiments/spatial_hazard/space_time_v2.py`.
