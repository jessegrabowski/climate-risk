# Flood recording curve, and floods in the shared-or-separate test (task 27 Nov b, part 4, first half)

**Answer: floods and storms moved alike only when floods are matched by place; with a date-only rule floods rose about twice as much as storms. Under both rules both rose clearly more than earthquakes. How much flood recording improved is therefore not pinned down.**

Share of physical events that EM-DAT lists, 2015-23 over 1981-89 (89% intervals; country effects):

| Flood counting rule | Flood | Flood over storm | Flood over earthquake |
|---|---|---|---|
| Place (main, as the task asks) | 1.96 (1.70-2.23) | 1.12 (0.90-1.35) | 1.82 (1.38-2.28) |
| Date only, same rule every year | 3.33 (2.89-3.72) | 1.91 (1.54-2.28) | 3.09 (2.31-3.81) |
| All listed floods, unmatched | 4.03 (3.58-4.48) | 2.31 (1.88-2.72) | 3.76 (2.82-4.58) |

Storms: 1.75 (1.51-2.01). Earthquakes: 1.06 (0.90-1.37). Storm over earthquake: 1.62 (1.17-2.00).

## Flood recording level against 2015-23 (country effects)
| Rule | 1981 | 1990 | 1999 | 2005 | 2010 | 2023 |
|---|---|---|---|---|---|---|
| Place | 0.44 | 0.65 | 0.97 | 1.10 | 0.93 | 1.23 |
| Date only | 0.25 | 0.39 | 0.74 | 1.34 | 0.85 | 1.12 |

**Why they differ:** EM-DAT names flooded districts almost only from 2000. From then the place rule is stricter and matches less often, which pushes the place curve down after 2000. The date rule is the same every year but matches many floods by chance (28e).

## One curve or separate curves (LOO difference against separate, standard error)
| Rule | Same shape, own size | One common curve |
|---|---|---|
| Place | -2.0 (1.2) | -3.9 (3.7) |
| Date only | -0.6 (1.0) | -40.6 (9.8) |

With place matching the data cannot tell the three apart by prediction. With dates only, one common curve is clearly worse.

## Large floods and reporting
- Floods with 100+ deaths also rose in listing: 1.66 (1.12-2.21) by date. Storms with 100+ deaths: 0.68 (0.44-1.01).
- All minus 100+ deaths ("reporting" part), flood: place 1.49 (1.01-2.03), date 2.00 (1.32-2.72); storm 2.61 (1.52-3.85) by place run.

## Limits
- Physical floods come from the GloFAS river reanalysis (10,000+ people near); flash floods are poorly seen.
- A rise in listings can also mean more harm per physical flood, not only better recording.
- Rows: 3,481 flood country-years with 34,001 physical floods and 1,817 (place) or 2,538 (date) recorded. 281 flood rows without GDP dropped. A few fits had 1-3 divergences; largest r_hat 1.02.

Files: `changes.csv`, `curves.csv`, `models.csv`, `slopes.csv`, `loo.csv`, `rows.csv`. Code: `experiments/recording_anchor/flood_curves.py`.
