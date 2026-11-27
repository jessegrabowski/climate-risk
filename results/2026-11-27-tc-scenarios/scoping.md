# Future tropical-cyclone hazard for scenarios: scoping (task 27 Nov, part 3)

Nothing was built or downloaded beyond catalogue entries and web pages.

**Yes, CLIMADA documents a way: it rescales how often storms occur.** `TropCyclone.apply_climate_scenario_knu` (checked in the installed 6.2.0 source) changes event **frequencies** by basin and storm category; tracks and wind speeds stay as observed. Basis: Knutson et al. 2020 projections converted to any baseline by Jewson 2021, following global temperature. RCP 2.6/4.5/6.0/8.5 (not SSPs), 5-year steps to 2100; basins North Atlantic, West and East Pacific, North and South Indian, South Pacific.

**The change is uncertain, even in sign.** Total storm frequency, RCP 4.5, 2050 against 1980-2022, median (5th to 95th percentile): West Pacific -6% (-18 to +9), North Atlantic -8% (-21 to +15), North Indian -2% (-21 to +15), South Pacific -10% (-25 to +2).

| Option | Scenarios, horizons | Gives `tc_share_34kt` change per country and scenario? |
|---|---|---|
| A. CLIMADA rescaling of our IBTrACS storms | 4 RCPs, to 2100 | **Yes.** Needs wind footprints rebuilt per storm (we saved only yearly maxima), then the yearly chance of 17.5 m/s in each cell |
| B. CLIMADA Data API future sets (synthetic "random walk" tracks, 150 arcsec, per country) | RCP 2.6/4.5/6.0 for 2040/60/80; RCP 8.5 listed only for 2040/60 for the one country queried | Likely yes. Catalogue text does not say how the climate change was applied |
| C. STORM sets on the same API | RCP 8.5 only, 2015-2050; 3 global sets listed (description names 4 climate models) | Yes, but one scenario. Tracks include each model's change signal |
| D. CHAZ wind maps (Meiler et al. 2026) | SSP2-4.5/3-7.0/5-8.5; 2041-60 and 2081-2100; 6 climate models | **Not directly.** Published as return-period and intensity maps with 33 and 50 m/s thresholds: usable for a 64 kt share, not 34 kt |

**Suggestion:** A first (same storms and wind model as our historical variable; spans the percentiles), with D as a check on strong-storm direction. A and B cannot show storms shifting to new places (A by construction; B not established).

**Not verified:** the Knutson and Jewson papers were not read (publisher refused access; title and year checked through Crossref, numbers taken from CLIMADA's code). The Dryad data of option D was not opened.

## Sources retrieved 27 Nov 2026
- CLIMADA API reference: https://climada-python.readthedocs.io/en/stable/api/climada/climada.hazard.trop_cyclone.html
- CLIMADA tutorial: https://climada-python.readthedocs.io/en/stable/user-guide/climada_hazard_TropCyclone.html
- Knutson projection data record (CC BY 4.0): https://zenodo.org/api/records/4757343
- Data API type and global list: https://climada.ethz.ch/data-api/v1/data_type/tropical_cyclone/ and https://climada.ethz.ch/data-api/v1/dataset/?data_type=tropical_cyclone&spatial_coverage=global&status=active&limit=1000 (country query: Philippines)
- CHAZ maps paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12858913/ (data: doi 10.5061/dryad.qfttdz0vz; code: https://zenodo.org/api/records/16058513)
- Not retrieved: https://doi.org/10.1175/BAMS-D-18-0194.1 , https://doi.org/10.1175/JAMC-D-21-0102.1
