Getting the data
================

``climate_risk`` ships no data. Every source is fetched into the :doc:`cache directory
<cache-directory>` you name, and most of them are fetched by the library itself the first time
you ask for them. Some are not, because their publishers forbid automated download. Those are the
wall a new user hits, so they come first.

Sources you must obtain by hand
-------------------------------

Each of these is declared as a :class:`~climate_risk.data.source.ManualSource`. Nothing downloads
them. A loader that needs one and does not find it raises
:class:`NotImplementedError` naming the license, the homepage, and the exact path the file must be
placed at.

.. list-table::
   :header-rows: 1
   :widths: 14 26 24 18 18

   * - Source
     - What it is
     - license
     - Place it at
     - Read by
   * - EM-DAT
     - The disaster event record: one row per recorded event, with damages and dates. The panel
       is built from this.
     - Free for non-commercial use with attribution. Redistribution is not permitted; users must
       register and download it themselves.
     - ``<cache_dir>/emdat.xlsx``
     - :func:`~climate_risk.data_functions.emdat_processing.load_emdat_events`
   * - GADM 4.1
     - Administrative boundaries worldwide, to level 4. Used to place events and to aggregate onto
       units.
     - Academic and other non-commercial use only. Redistribution, and use in a commercial product
       or service, require prior written permission.
     - ``<cache_dir>/gadm/gadm_410.gpkg``
     - :func:`~climate_risk.data.gadm.load_admin_units`
   * - CIESIN LECZ v3
     - Population and land area in the 0-5 m and 6-10 m low elevation coastal zones of every country, 1990,
       2000 and 2015, on four elevation models and four population grids.
     - CC BY 4.0. Downloading needs a free NASA Earthdata login, so it is placed by hand.
     - ``<cache_dir>/lecz/lecz-urban-rural-population-land-area-estimates-v3-xlsm.zip``
     - :func:`~climate_risk.data.lecz.load_lecz`
   * - Geo-Disasters
     - Geocoded EM-DAT footprints, 1990-2023, on GAUL 2015 geometries.
     - Geometries are (c) FAO 2015 under the GAUL 2015 Data License, non-commercial with
       attribution. Non-spatial attributes are CC BY 4.0.
     - ``<cache_dir>/geo_disasters/disaster_subnational_90_23.gpkg``
     - :func:`~climate_risk.data.geo_disasters.load_event_footprints`
   * - Penn World Table 10.0
     - Cross-country national accounts: output, capital stock, employment and prices.
     - CC BY 4.0.
     - ``<cache_dir>/pwt100.xlsx``
     - :func:`~climate_risk.data.pwt.load_pwt_data`
   * - RBI Database on Indian Economy
     - India's quarterly GDP by expenditure, quarterly balance of payments, monthly CPI by base year
       and monthly merchandise trade, as four workbooks.
     - Reserve Bank of India terms of use. Not redistributed with this package.
     - ``<cache_dir>/rbi/``, under the names DBIE exports them with
     - :mod:`climate_risk.data.rbi`

Where to obtain each:

- EM-DAT: https://public.emdat.be/, after registering for an account. Export the full record to
  ``xlsx``.
- GADM: https://gadm.org/download_world.html, the "Geopackage" download of version 4.1.
- Geo-Disasters: https://doi.org/10.5281/zenodo.15487667.
- LECZ v3: https://www.earthdata.nasa.gov/data/catalog/sedac-ciesin-sedac-lecz-urplaev3-3.00, after signing in
  to NASA Earthdata, the "xlsm" zip, unchanged.
- Penn World Table: https://www.rug.nl/ggdc/productivity/pwt/, version 10.0.
- RBI: https://data.rbi.org.in/, the four workbooks exported to ``xlsx`` and placed in
  ``<cache_dir>/rbi/`` under exactly these names, the space before ``.xlsx`` in the third included:

  - ``Quarterly Estimates of Gross Domestic Product (At Constant Prices) New Series (Base _ 2022-23).xlsx``
  - ``Indias Overall Balance of Payments - Quarterly - US Dollar.xlsx``
  - ``Consumer Price Index - Rural, Urban, Combined (State-Wise) .xlsx``
  - ``Indias Foreign Trade - US Dollar.xlsx``

  Each is pinned to the release retrieved on 2026-09-24 by its SHA-256, because DBIE reissues a
  workbook under the same name as its data are revised. A later export raises with the hash it found.

Rename the download to the filename in the table. The loaders look for that exact name, and PWT in
particular publishes under a version-stamped name that does not match.

Sources that download themselves
--------------------------------

These are declared as :class:`~climate_risk.data.source.DataSource` and fetched on first use by
:func:`~climate_risk.data.fetch.fetch`. No account, no key, nothing to place by hand.

.. list-table::
   :header-rows: 1
   :widths: 18 34 16 32

   * - Source
     - What it is
     - license
     - Loader
   * - SSP Basic Elements 3.2
     - The official scenario paths of each country's population and GDP per head, for the five shared
       socioeconomic pathways, to 2100.
     - IIASA license adapted from CC BY 4.0. Reproducing a substantial portion is prohibited.
     - :func:`~climate_risk.data.ssp.load_ssp_paths`
   * - NOAA CO2
     - Annual mean atmospheric CO2 at Mauna Loa.
     - Public domain
     - :func:`~climate_risk.data.co2.load_co2_data`
   * - NOAA ocean heat
     - Seasonal ocean heat content, 0-700 m.
     - Public domain
     - :func:`~climate_risk.data.ocean_heat.load_ocean_heat_data`
   * - HadCRUT5
     - Gridded surface temperature anomalies, ensemble mean.
     - Open Government license v3
     - :func:`~climate_risk.data.hadcrut.load_hadcrut_data`
   * - GPCC
     - Gridded monthly precipitation from gauges: the reanalyzed record to 2020, continued by the
       near-real-time monitoring product. The loader returns the station count behind each reading
       alongside it.
     - CC BY 4.0
     - :func:`~climate_risk.data.gpcc.load_gpcc_data`
   * - GeoNames
     - The place-name gazetteer, per country, used to geocode event locations.
     - CC BY 4.0
     - :func:`~climate_risk.data.geonames.load_place_points`
   * - HydroRIVERS v1.0
     - River network geometries with stream order.
     - HydroSHEDS License Agreement
     - :func:`~climate_risk.data_functions.rivers_data_loader.load_rivers_data`
   * - World Bank boundaries
     - Country polygons at 1:10m.
     - CC BY 4.0
     - :func:`~climate_risk.data_functions.shapefiles_data_loader.load_shapefile`
   * - GSHHG 2.3.7
     - Global coastlines.
     - LGPL
     - :func:`~climate_risk.data_functions.shapefiles_data_loader.load_shapefile`
   * - GHS-POP R2023A
     - Global population rasters at 30 arcsecond resolution, one per five-year epoch from 1975.
     - European Commission reuse notice, attribution required
     - :func:`~climate_risk.data.ghsl.population_on_cells`
   * - CHIRPS v3
     - Precipitation over land in five-day totals, 60S to 60N at 0.05 degrees, one global file
       per year from 1981.
     - Public domain, citation requested
     - :func:`~climate_risk.data.chirps.load_chirps_pentads`
   * - ADT-HURSAT
     - Satellite estimates of tropical cyclone intensity, one file per storm, 1978 to 2024.
     - NOAA/NCEI public data
     - :func:`~climate_risk.data.adt_hursat.load_adt_hursat`

GPCC and GHS-POP are the large ones. GPCC is fetched an archive per decade and a further archive per
month after 2020, and GHS-POP is roughly a gigabyte per epoch. A country panel needs GPCC but not
GHS-POP, so a cache can stay small as long as the geospatial models are not being run.

CHIRPS is about 0.9 GB per year, so about 37 GB for the whole record. The loader reads a year's
file in place and returns it unread, so a region costs only the cells it covers.

ADT-HURSAT is small, about 225 MB, but it is 4,853 files fetched one request each. NOAA's bucket
answers each in about a second, so a cold build takes over an hour. The dataset is static, so that
happens once per cache.

Services queried live
---------------------

Six sources answer a query instead of serving a file, and are declared as
:class:`~climate_risk.data.source.ApiSource`. The response is cached like anything else, so a warm
run does not call them again.

.. list-table::
   :header-rows: 1
   :widths: 18 34 16 32

   * - Service
     - What it is
     - license
     - Loader
   * - World Bank Indicators
     - Development indicators: population, GDP, urbanization and the rest of the country-year
       panel's covariates.
     - CC BY 4.0
     - :func:`~climate_risk.data.world_bank.load_wb_data`
   * - FRED
     - The foreign block, meaning the external conditions a small open economy takes as given:
       US and world macroeconomic series.
     - Terms of the St. Louis Fed
     - :func:`~climate_risk.data.fred.load_fred_data`
   * - ILOSTAT
     - Labour income as a share of GDP, estimated from harmonized survey microdata. Not
       interchangeable with Penn World Table's national-accounts measure of the same concept.
     - ILO terms of use
     - :func:`~climate_risk.data.ilo.load_labour_income_share`
   * - IMF IMTS
     - Bilateral merchandise trade, used to build partner activity.
     - (c) International Monetary Fund
     - :func:`~climate_risk.data.partner_activity.load_partner_activity`
   * - IMF World Economic Outlook
     - General government gross debt as a share of GDP. The most recent years are projections.
     - (c) International Monetary Fund
     - :func:`~climate_risk.data.weo.load_government_debt`
   * - Nominatim
     - OpenStreetMap geocoding, as a fallback when the gazetteer cannot place a name.
     - ODbL 1.0
     - :func:`~climate_risk.data.osm.osm_geocoder`

Nominatim's usage policy caps requests at one per second, and the loader honors it. Geocoding a
country's events for the first time therefore takes as long as it takes.

Services that need a key
------------------------

The Copernicus Climate Data Store serves its datasets to registered users only, and so does the
Early Warning Data Store, which serves the flood datasets such as GloFAS with the same key. A loader
requests what it needs through :func:`~climate_risk.data.copernicus.retrieve`, which stores the
answer under the loader's directory in the cache. A year already there needs no key.

.. list-table::
   :header-rows: 1
   :widths: 18 34 16 32

   * - Dataset
     - What it is
     - license
     - Loader
   * - GTSM reanalysis
     - Daily maximum storm surge from the Global Tide and Surge Model, forced with ERA5, 1950 to
       2024, one request per year.
     - CC BY 4.0
     - :func:`~climate_risk.data.gtsm.load_gtsm_surge`
   * - ERA5 daily statistics
     - Daily precipitation totals from the ECMWF reanalysis, on a 0.25 degree grid from 1940, one
       request per year.
     - CC BY 4.0
     - :func:`~climate_risk.data.era5.load_era5_precipitation`
   * - ERA5-Land monthly means
     - Soil moisture, 2 m temperature, precipitation and potential evaporation from the ECMWF land
       reanalysis, on a 0.1 degree grid from 1950, one request per year.
     - CC BY 4.0
     - :func:`~climate_risk.data.era5_land.load_era5_land_monthly`
   * - CMIP6 extreme precipitation index
     - Yearly largest five-day precipitation total (Rx5day) from one CMIP6 climate model, for the historical run
       or a scenario, on the model's own grid. One request per model, experiment, member, period and version.
     - CMIP6 indicators dataset licence (CICERO)
     - :func:`~climate_risk.data.cmip6_rx5day.load_cmip6_rx5day`
   * - CMIP6 monthly data
     - Monthly mean near-surface air temperature or precipitation from one CMIP6 climate model, for the historical run
       or a scenario, on the model's own grid. One request per variable, model and experiment, for the whole run.
     - CMIP6 - Data Access - Terms of Use
     - :func:`~climate_risk.data.cmip6_monthly.load_cmip6_monthly`
   * - GloFAS river discharge
     - Daily river discharge from the Global Flood Awareness System's reanalysis, on a 0.05 degree grid from 1979,
       one request per year.
     - CEMS-FLOODS datasets licence
     - :func:`~climate_risk.data.glofas.load_glofas_discharge`

A year of ERA5 daily precipitation for the globe is a download of about 630 MB. Two years requested in
December 2026 took 12 and 27 seconds from request to file. A year of ERA5-Land monthly means for the
globe is about 210 MB, and 2005, requested in December 2026, took 81 seconds. The historical runs of
ACCESS-CM2, 1850 to 2014, are about 150 MB for monthly air temperature and 200 MB for monthly
precipitation, and took 80 and 85 seconds. A year of GloFAS discharge for the globe is a download of
about 2.5 GB, and 32 GB in memory. The year 2005, requested in December 2026, took 115 seconds. A
request the Data Store takes longer to prepare waits in its queue, and an earlier request to the
flood data store waited about three and a half hours.

Setting up access takes four steps, once per machine and once per dataset for the license:

1. Register or sign in at https://cds.climate.copernicus.eu.
2. Copy the personal access token from your profile page.
3. Write it to ``~/.cdsapirc``, then make the file readable only by you with
   ``chmod 600 ~/.cdsapirc``:

   .. code-block:: text

       url: https://cds.climate.copernicus.eu/api
       key: <your personal access token>

4. Accept the dataset's license on the Download tab of its page, at the bottom under the terms of
   use. For GTSM that is
   https://cds.climate.copernicus.eu/datasets/sis-water-level-change-timeseries-cmip6?tab=download,
   for ERA5 daily statistics
   https://cds.climate.copernicus.eu/datasets/derived-era5-single-levels-daily-statistics?tab=download,
   for ERA5-Land monthly means
   https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means?tab=download,
   for the CMIP6 extreme precipitation index
   https://cds.climate.copernicus.eu/datasets/sis-extreme-indices-cmip6?tab=download,
   for the CMIP6 monthly data
   https://cds.climate.copernicus.eu/datasets/projections-cmip6?tab=download,
   and for GloFAS river discharge, on the separate flood data store,
   https://ewds.climate.copernicus.eu/datasets/cems-glofas-historical?tab=download.
   The form above it builds a request by hand, and the loader sends its own, so nothing on it needs
   filling in.

Without a key, the loader raises with these steps. Without the license, the store refuses the
request with a link to the page where it is accepted. Requests queue on each store, so a year it has
not served recently can wait there for minutes.

Shipped with the package
------------------------

One file is redistributed inside the wheel: the IPCC AR6 SYR CSB.2 Figure 1(a) emissions workbook,
read by :func:`~climate_risk.data.ipcc.process_ipcc_scenarios`. It is CC BY 4.0, and it is vendored
because SEDAC, which published it, was decommissioned in June 2025 and no successor serves the file
to an unattended client. Its full attribution is in ``climate_risk/data/vendored/ATTRIBUTION.md``.

Attribution
-----------

The licenses above are the publishers', not this package's. Redistributing anything derived from
EM-DAT, GADM or the GAUL geometries in Geo-Disasters is restricted, and the rest require
attribution. Every source carries its citation string on its declaration, as ``CO2.citation`` or
``GADM.citation``, so the text to credit is available from the object the loader used.
