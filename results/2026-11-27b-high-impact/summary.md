# Harm against reporting: events with 100 or more deaths (task 27 Nov b, part 3)

**Answer: for storms, deadly events per physical storm fell, so under the task's assumption the rise in recording is even larger (about 2.9 times). For earthquakes, neither harm nor recording shows a clear change.** I would not rely on the size of the storm figure; see below.

**Working assumption (not yet sourced):** events with 100 or more deaths are almost always recorded, so their curve shows harm per physical event (exposure, adaptation), not reporting. Reporting curve = all-events curve minus this curve, on the log scale.

**Change, 2015-23 divided by 1981-89** (median, 89% interval):

| Curve | Storms | Earthquakes |
|---|---|---|
| All listed events (part 2) | 1.88 (1.65 to 2.14) | 1.11 (0.90 to 1.44) |
| 100+ deaths (read as harm) | 0.66 (0.42 to 0.94) | 1.04 (0.71 to 1.53) |
| **Difference (read as reporting)** | **2.86 (1.77 to 4.13)** | **1.07 (0.58 to 1.53)** |
| Difference, with country effects | 2.60 (1.49 to 3.85) | 1.08 (0.62 to 1.62) |

Storm reporting change over earthquake reporting change: 2.7 (1.3 to 4.6); with country effects 2.4 (1.0 to 4.2).

![High-impact curves](high_impact_curves.png)

**Share of physical events reaching 100 deaths** (89% interval):

| Years | Storms | Earthquakes |
|---|---|---|
| 1981-89 | 8.1% (6.5 to 9.8) | 7.4% (4.3 to 11.9) |
| 1990-99 | 6.8% (5.5 to 8.3) | 9.3% (6.5 to 13.0) |
| 2000-09 | 4.3% (3.3 to 5.5) | 12.2% (8.7 to 16.6) |
| 2010-19 | 2.1% (1.4 to 3.0) | 9.1% (6.4 to 12.6) |
| 2020-23 | 3.2% (2.0 to 5.0) | 11.6% (6.6 to 18.9) |

## Why to be careful
- **Deaths are a narrow kind of harm.** EM-DAT also lists events for people affected, not only deaths. Better warnings and shelters can cut storm deaths while the chance of a listable storm stays the same. Then subtracting the death curve overstates the rise in recording. This was not tested.
- If deadly events were also under-recorded early on, the error goes the other way.
- Events with a blank death figure (about a fifth of cyclones and a third of earthquakes in EM-DAT) count as under 100.
- Earthquakes use matched events only; part 1 found 50 EM-DAT quakes with 100+ deaths without a physical partner.
- Few events (storms 183, earthquakes 77), so intervals are wide. The two fits are independent, and their draws were paired as such.
- Storm shares compare EM-DAT counts with physical counts; storms are not matched one by one. Rows without GDP are left out.

No priors changed from part 2. One divergence in the country-effect fit; largest r_hat 1.01.

Files: `curves.csv`, `changes.csv`, `share_100_deaths.csv`, `slopes.csv`, `models.csv`. Code: `experiments/recording_anchor/curves.py`.
