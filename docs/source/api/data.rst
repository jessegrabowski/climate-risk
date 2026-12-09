.. _api_data:

Data sources and loaders
========================

.. currentmodule:: climate_risk.data

Every loader takes the cache directory and returns a frame. It comes first, except where a loader
is scoped to one country, shapefile or epoch, which takes that first: ``load_shapefile("world",
cache_dir)``. There is no default cache directory and no environment variable, so the path is
resolved once at the edge and passed down.

Loaders
-------

These fetch on a cold cache, read from disk on a warm one, and re-fetch under ``force_reload=True``.

.. autosummary::
    :toctree: generated/

    ~ssp.load_ssp_paths
    ~co2.load_co2_data
    ~ocean_heat.load_ocean_heat_data
    ~hadcrut.load_hadcrut_data
    ~hadcrut.load_global_temperature
    ~usgs.load_comcat_earthquakes
    ~roni.load_roni_data
    ~ibtracs.load_ibtracs
    ~chirps.load_chirps_pentads
    ~adt_hursat.load_adt_hursat
    ~gtsm.load_gtsm_surge
    ~era5.load_era5_precipitation
    ~era5_land.load_era5_land_monthly
    ~cmip6_rx5day.load_cmip6_rx5day
    ~cmip6_monthly.load_cmip6_monthly
    ~glofas.load_glofas_discharge
    ~copernicus_dem.load_dem_tile
    ~copernicus_dem.load_dem_tile_list
    ~gpcc.load_gpcc_data
    ~ipcc.process_ipcc_scenarios
    ~forcing.load_effective_radiative_forcing
    ~world_bank.load_wb_data
    ~fred.load_fred_data
    ~bis.load_real_effective_exchange_rate
    ~ilo.load_labour_income_share
    ~deflate.load_price_level
    ~partner_activity.load_partner_activity
    ~weo.load_government_debt
    ~ghsl.population_on_cells
    ~hadcrut.temperature_on_cells
    ~gpcc.precipitation_on_cells
    ~cell_samples.load_cell_unit_overlaps
    ~cell_samples.load_cell_distances_to

Loaders for manually obtained sources
-------------------------------------

These upstreams are published under terms that forbid automated download. Nothing in the
library fetches them: the file has to be placed in the cache by hand, and the loader raises with
the license and the expected path until it is there.

.. autosummary::
    :toctree: generated/

    ~pwt.load_pwt_data
    ~rbi.load_rbi_quarterly_gdp
    ~rbi.load_rbi_current_account
    ~rbi.load_rbi_cpi
    ~rbi.load_rbi_monthly_trade
    ~rbi.load_rbi_district_deposits_and_credit
    ~rbi.load_rbi_district_deposit_types
    ~rbi.load_rbi_district_bank_credit
    ~rbi.load_rbi_nbfc_sector_credit
    ~rbi.rbi_directory
    ~rbi.rbi_fingerprints
    ~gadm.load_admin_units
    ~gadm.load_units_in_country
    ~geo_disasters.load_event_locations
    ~geo_disasters.load_event_footprints
    ~geo_disasters.load_resolved_units

Pure transforms
---------------

The parsing half of each loader, separated from fetching so it can be exercised without the
network. Each takes what the loader read from disk, plus any reference data the shaping needs, and
returns the frame the loader caches.

.. autosummary::
    :toctree: generated/

    ~co2.transform_co2
    ~ocean_heat.transform_ocean_heat
    ~hadcrut.transform_hadcrut
    ~hadcrut.transform_global_temperature
    ~usgs.transform_comcat
    ~roni.transform_roni
    ~ibtracs.transform_ibtracs
    ~chirps.transform_chirps_pentads
    ~adt_hursat.transform_storm_list
    ~adt_hursat.transform_adt_hursat_storm
    ~gtsm.transform_surge_months
    ~era5.transform_era5_precipitation
    ~era5_land.transform_era5_land_months
    ~cmip6_rx5day.transform_cmip6_rx5day
    ~cmip6_monthly.transform_cmip6_monthly
    ~glofas.transform_glofas_discharge
    ~copernicus_dem.transform_dem_tile
    ~copernicus_dem.transform_tile_list
    ~gpcc.transform_gpcc
    ~ipcc.transform_ipcc
    ~world_bank.transform_world_bank
    ~fred.transform_fred
    ~bis.transform_effective_exchange_rate
    ~ilo.transform_labour_share
    ~partner_activity.transform_partner_activity
    ~weo.transform_government_debt
    ~pwt.transform_pwt
    ~ssp.transform_ssp_paths
    ~rbi.transform_quarterly_gdp
    ~rbi.transform_current_account
    ~rbi.transform_all_india_cpi
    ~rbi.transform_monthly_trade
    ~rbi.transform_district_deposits_and_credit
    ~rbi.transform_district_deposit_types
    ~rbi.transform_district_bank_credit
    ~rbi.transform_nbfc_sector_credit
    ~rbi.fiscal_quarter_to_period
    ~rbi.fiscal_year_start
    ~rbi.sum_complete_years

Aggregating over time
---------------------

Loaders that publish below a year take a ``frequency`` and average each period. The vocabulary is
shared with the panel builders, so a monthly panel and a monthly CO2 series land on the same dates.

.. autosummary::
    :toctree: generated/

    ~frequency.mean_by_period
    ~hadcrut.annual_anomalies
    ~roni.annual_roni
    ~gpcc.annual_precipitation

Constant dollars
----------------

A money column is comparable across years only once the price level is divided out of it. Use
:func:`~deflate.deflate` on amounts measured in the dollars of the year beside them, and
:func:`~deflate.rebase` on amounts already held constant in one year's dollars, as EM-DAT's
adjusted damages are.

.. autosummary::
    :toctree: generated/

    ~deflate.annual_price_level
    ~deflate.deflation_factors
    ~deflate.deflate
    ~deflate.rebase

Declaring a source
------------------

A source is declared beside the loader that reads it, carrying its license and citation. The four
kinds differ in what they can do: :class:`~source.DataSource` is fetchable,
:class:`~source.ManualSource` has no URL because automated download is
forbidden, :class:`~source.ApiSource` answers queries rather than serving a
file, and :class:`~source.VendoredSource` ships inside the package because
nothing serves it any more.

.. autosummary::
    :toctree: generated/

    ~source.DataSource
    ~source.ManualSource
    ~source.ApiSource
    ~source.VendoredSource
    ~source.ShapefileArchive
    ~fetch.fetch

Caching
-------

.. autosummary::
    :toctree: generated/

    ~cache.cached
    ~cache.CacheFormat
    ~cache.pandas_parquet
    ~cache.polars_parquet
    ~cache.geo_parquet
    ~cache.netcdf_cftime_array
    ~cache.cache_key
    ~cache.builder_fingerprint
    ~cell_samples.features_fingerprint

Cache layout
------------

Where each source lives inside the cache directory.

.. autosummary::
    :toctree: generated/

    ~cell_samples.cell_samples_dir
    ~forcing.forcing_dir
    ~gadm.gadm_dir
    ~gadm.gadm_path
    ~geo_disasters.geo_disasters_dir
    ~geo_disasters.geo_disasters_path
    ~geonames.geonames_dir
    ~ghsl.ghsl_dir
    ~osm.osm_dir

Resolving place names
---------------------

EM-DAT records locations as free text. These turn that text into administrative units, and rank
candidates when one name reaches more than one place.

.. autosummary::
    :toctree: generated/

    ~place_names.Gazetteer
    ~place_names.read_gazetteer
    ~place_names.resolve_place
    ~place_names.resolve_event_places
    ~place_names.Placement
    ~place_names.Unit
    ~place_names.match_key
    ~place_names.name_shapes
    ~place_names.names_no_unit
    ~place_names.nearest_name
    ~place_names.container_parts
    ~place_names.successor_state
    ~place_names.repair_mojibake
    ~place_names.read_name_corrections
    ~place_names.keying_fingerprint

Geocoders
---------

A geocoder maps a place name to points. :func:`~placement.available_geocoders` yields the point
sources that can answer for a country, most trusted first, and the scoring helpers turn candidate
points into units.

.. autosummary::
    :toctree: generated/

    ~placement.available_geocoders
    ~geonames.geonames_geocoder
    ~geonames.load_place_points
    ~geonames.country_dump
    ~geonames.read_country_codes
    ~osm.osm_geocoder
    ~osm.search_nominatim
    ~osm.read_osm_places
    ~osm.record_lookups
    ~osm.NominatimAnswer
    ~geocoding.score_geocoder
    ~geocoding.ScoredName
    ~geocoding.units_containing_points
    ~geocoding.units_from_geocoders
    ~geocoding.unambiguous_units

Administrative units and event footprints
-----------------------------------------

.. autosummary::
    :toctree: generated/

    ~gadm.administered_territories
    ~rbi.read_rbi_district_gadm_crosswalk
    ~forcing.forcing_source
    ~geo_disasters.resolve_to_gadm
    ~geo_disasters.compare_event_units
    ~geo_disasters.event_unit_ids
    ~geo_disasters.unit_names
    ~geo_disasters.normalize_unit_name
    ~ghsl.population_source
    ~ghsl.population_raster
    ~ibtracs.ibtracs_tracks
    ~chirps.pentad_source
    ~copernicus_dem.tile_source
    ~copernicus_dem.tile_list_source
    ~copernicus_dem.tile_name
    ~adt_hursat.storm_source
    ~gtsm.gtsm_surge_request
    ~era5.era5_precipitation_request
    ~era5_land.era5_land_request
    ~cmip6_rx5day.cmip6_rx5day_request
    ~cmip6_monthly.cmip6_monthly_request
    ~glofas.glofas_request
    ~copernicus.retrieve
    ~gpcc.GriddedProduct
    ~gpcc.coverage_of
    ~model_frame.event_windows
