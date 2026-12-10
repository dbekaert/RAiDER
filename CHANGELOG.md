# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [PEP 440](https://www.python.org/dev/peps/pep-0440/)
and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0]
### Fixed
* [810](https://github.com/dbekaert/RAiDER/pull/810) - Fixed `checkContainment_raw` returning `False` for every weather model contained in the world box -- that is, every regional model. The final branch returned a bare `False` instead of testing whether the model covered the requested bounds, so cached raw files always looked unusable and `prepareWeatherModel` re-downloaded data already on disk.
* [810](https://github.com/dbekaert/RAiDER/pull/810) - Pinned pandas<3: pandas 3 returns read-only arrays, which RAiDER writes into in place (e.g. interpolator.fillna3D), so every weather model failed to load.
* [839](https://github.com/dbekaert/RAiDER/pull/839) - Fixed three bugs with issue tickets (#825, #676, #834), with regression tests for each:
  * `interpolateDEM` gave stations without an `Hgt_m` column the wrong heights unless the file was sorted by descending latitude ([825](https://github.com/dbekaert/RAiDER/issues/825)).
  * The run config's `look_dir` now reaches `Raytracing`, so left-looking sensors such as NISAR get the correct geometry ([676](https://github.com/dbekaert/RAiDER/issues/676)).
  * `get_s3_file` returns `None` instead of raising `KeyError` for an empty S3 prefix, uploaded S3 keys always use `/`, and three `calcDelaysGUNW` error messages now have a space before the S3 URL ([834](https://github.com/dbekaert/RAiDER/issues/834)).
* [837](https://github.com/dbekaert/RAiDER/pull/837) - Stopped `calcgeoh` from overwriting the caller's temperature with virtual temperature ([819](https://github.com/dbekaert/RAiDER/issues/819)). It multiplied a view of `t` in place, so the ERA-5 model-level download saved virtual temperature as `t`, and `_load_model_level` then applied the moisture factor again, leaving `_t` and everything derived from it (`_find_e`, both refractivities) too warm by `(1 + 0.609133 q)^2`. Heights were unaffected. Delays change for every ERA-5 and HRES model-level run: on the regenerated fixtures this fix alone raises the zenith total delay at sea level by +0.9 to +13.0 mm (equatorial Brazil +8.4 to +13.0, Los Angeles +0.9 to +3.7, Alaska +2.3 to +3.2) and lowers the temperature there by up to 6.6 K.
  * ERA-5 model-level raw files downloaded by v0.6.0 or later, before this fix, store virtual temperature as `t`, and `prepareWeatherModel` reuses existing raw files. `_load_model_level` now warns about them and asks for the file to be deleted and re-downloaded: files that carry `z_surface` are detected by re-integrating their lowest model level and comparing it with the stored `z` cube (exact for a correct file, 3-12 cm off on the fixtures' raws), and the fallback warning for files without `z_surface`, added for #812, now also names the virtual-temperature problem.
  * Regenerated the three processed ERA-5 fixtures in `test/weather_files` from their raw 2023 downloads, which is the regeneration the #812 entry anticipates: they now carry both this fix and the #812 surface-geopotential fix. The regeneration also replaces columns that were physically impossible in the previous fixtures (193 K at sea level over equatorial Brazil, fill values at the surface over Alaska; no golden value sampled them). Updated the `test_intersect`/`test_slant` goldens: +1.3 to +1.8 mm from this fix and -3.0 to -4.3 mm from #812, a net -1.5 to -2.6 mm.
  * Tightened `test_column_heights_start_at_the_surface` (added for #812) from `atol=0.02` to `atol=1e-6` and replaced its comment, since the room it left for this bug is no longer needed; it now also guards against this bug end to end.
  * Added `test/scripts/regenerate_era5_fixtures.py` to rebuild those fixtures reproducibly without network access, `test_fixture_sanity.py` to check every processed fixture for physically implausible values, and regression tests for this fix, and dropped the `.copy()` workaround from `test_downstream_opera_tropo.py`.
* [820](https://github.com/dbekaert/RAiDER/pull/820) - Fixed [812](https://github.com/dbekaert/RAiDER/issues/812): Start the ERA-5 model-level hydrostatic integration at the terrain surface instead of the lowest full model level. The fetch step now keeps the downloaded surface geopotential as its own `z_surface` variable alongside the recomputed full-level `z` cube instead of discarding it, and `_load_model_level` passes it to `_calculategeoh`, whose contract is the true surface geopotential. Previously the loader passed `z[0]` (the lowest full level, ~10 m above ground), shifting every reconstructed column up by a near-uniform +9.4 to +10.2 m; ERA-5 model-level delays drop by about 3 mm as a result (2.8 to 3.5 mm mean ZTD over 0-2 km on the three tracked ERA-5 raws, 2.5 mm of it hydrostatic; individual nodes range wider over steep terrain). The reader now keys the surface fields (`lnsp`, `z_surface`, and a pre-v0.6.0 `z`) on their stored layout rather than on the model that wrote the file -- no level axis, a size-1 level axis of their own, or the shared level axis with the field on one level and NaN (or the same field) on the others -- and raises on anything else. Raw files written before v0.6.0, which store the downloaded surface geopotential itself in `z`, load correctly again: since v0.6.0 they produced all-NaN heights without an error. HRES model-level files go through the same reader. Files fetched by v0.6.0 up to this change carry only the full-level cube and still fall back to its lowest level, now with a warning naming the file and the remedy (delete it to re-download), since `processWM` reuses cached raws. The processed ERA-5 fixtures and the `test_intersect`/`test_slant` goldens regenerated in [822](https://github.com/dbekaert/RAiDER/pull/822) were built through that fallback and still carry the pre-fix offset; they are to be regenerated together once [819](https://github.com/dbekaert/RAiDER/issues/819) lands.
* [836](https://github.com/dbekaert/RAiDER/pull/836) - Fixed a `TypeError` in `HRES.load_weather` by comparing the UTC-aware model time against a UTC-aware 2013-06-26 cutoff, and added a regression test.
* [822](https://github.com/dbekaert/RAiDER/pull/822) - Fixed a height-datum mismatch that biased GNSS zenith delays. The weather-model cube's z-axis is geoid-referenced (the ERA-5 convention) but GNSS station heights are ellipsoidal, and the two were mixed without conversion, displacing the integration surface by the geoid undulation (15-35 m in CONUS) for a ~5-9 mm positive ZTD bias. Heights are now converted to geoid via EPSG:9518 at the one place that needs it, weather-model sampling; `tropo_delay` reads its two consumers separately so the line-of-sight path keeps the ellipsoidal heights its ECEF geometry requires. If the EGM2008 grid is unavailable both locally and from the PROJ CDN, the conversion is skipped with a warning naming the consequence rather than silently reintroducing the bias; the transform runs with `errcheck=True` and its output is checked for finiteness, since pyproj's default is to return `inf` rather than raise when it cannot fetch a grid. Also corrected docstrings in `geo_to_ht`, `weatherModel._get_heights` and `transformPoints`, and the delay cube's `z` attribute, which described geoid-referenced heights as ellipsoidal.
* [826](https://github.com/dbekaert/RAiDER/pull/826) - Restored the half-level average in `calcgeoh`'s full-level pressure. ECMWF hybrid coordinates define pressure on half levels and the full-level value is the mean of the two that bracket it, but `calcgeoh` returned `ph_lev` alone -- the half level *above* -- while pairing it with `geopotential[idx_level]`, a full-level height. Every level was handed a pressure belonging roughly half a model layer higher (~145 m through the mid troposphere), biasing every level low and the integrated hydrostatic delay with it by **-42.24 mm of ZTD** on a moist US Standard Atmosphere sampled onto the 137-level HRES grid. Generalising the choice to `p = (1-a)*ph_above + a*ph_below` gives an error linear at +84.5 mm per unit `a`, zero at the ECMWF definition `a = 0.5`; the shipped code sat at `a = 0`. Against Saastamoinen's closed form on real HRES columns the residual falls from 31.5 mm to 1.55 mm RMS (bias -23.9 to -1.37 mm; terrain ramp +4.09 to -0.17 mm per km), and the bias reproduces against GNSS ZTD at ~540 sites using two independent analysis centres. The averaging was correct only between [fc7d0f59](https://github.com/dbekaert/RAiDER/commit/fc7d0f59) (2021-06-30) and [459763124](https://github.com/dbekaert/RAiDER/commit/459763124) (2021-12-04), where it was commented out inside a file move; v0.1.0 is the only release that ever shipped it correct. Note that [816](https://github.com/dbekaert/RAiDER/pull/816) removed two same-path errors of the opposite sign (+3.98 and +0.36 mm), so `dev` carried a larger net bias than v0.5.3 until this change. Delays change for every model-level weather model. Tracked processed ERA-5 fixtures and the test_intersect/test_slant goldens still reflect the previous pressure and are regenerated in #822.
* [823](https://github.com/dbekaert/RAiDER/pull/823) - Stopped the test suite from writing derived weather models into the repository. `combine_weather_files` writes the time-interpolated model next to its inputs, so fixtures pointing at tracked directories overwrote two committed `_timeInterp_` files under `test/gunw_test_data` and rewrote ~165 MB of derived models into `test/gunw_azimuth_test_data` on every run. The derived filenames come from the GUNW scene's fixed center time, so each run overwrote the previous one rather than accumulating, and a blanket `.gitignore` entry kept all of it out of `git status`. The derived products are now untracked, the entries that concealed them have been removed so a regression shows up in `git status`, and the weather-file fixtures hand tests a scratch directory of symlinks so the output lands outside the repo. A session-level check fails the run if a weather model appears in a tracked fixture directory. Because `tmp_path_factory` hands each worker its own directory, the fixtures are also safe to run under `pytest-xdist`, where parallel workers previously raced to write one file in the repository; the session check itself is not xdist-aware and has not been exercised under `-n`.
* [816](https://github.com/dbekaert/RAiDER/pull/816) - Stopped offering Herbie the retired University of Utah Pando mirrors when looking for HRRR data. Herbie tries each source it knows until one has the file, so the dead `pando`/`pando2` hosts only cost time when no source has the file -- but that is exactly what an availability check asks, and both hosts still resolve in DNS while accepting no connections. `check_hrrr_dataset_availability` therefore raised `ConnectTimeout` after ~150 s for an unavailable time instead of returning `False`; it now answers in ~1 s. The source list is filtered from the model's own Herbie template rather than hard-coded, so new mirrors are picked up automatically and each model keeps Herbie's ordering.
* [811](https://github.com/dbekaert/RAiDER/pull/811) - Fixed a north-south flip in the ECMWF/ERA-5 model-level reader. `_load_model_level` reversed only the level axis of the geopotential cube (`z[::-1]`) while `t`, `q`, and `lnsp` had their latitude axis reversed, leaving heights mirrored in latitude relative to the meteorology. Surface height and surface pressure were anti-correlated (r = -0.54 where physics requires ~+1); sea-level ZTD over a 3-degree box spanned 1621-3233 mm instead of 2239-2395 mm. The error is antisymmetric in latitude, so it largely cancels in a domain average while being severe at individual points.
* [801](https://github.com/dbekaert/RAiDER/pull/801) - Fixed the leap-year filter in `raiderStats.py` seasonal subsetting, which used Python `not` on a pandas Series instead of the element-wise `~`.
* [794](https://github.com/dbekaert/RAiDER/pull/794) - Circumvent ongoing migration of data in the UNR archive such that data from much of the eastern hemisphere is disrupted after 2023. 
* [787](https://github.com/dbekaert/RAiDER/pull/787) - Updated weather model uncertainty estimation and included error thresholds to discard unreliable observations.
* [782](https://github.com/dbekaert/RAiDER/pull/782) - Fixed bug with handling corrupted or non-existent UNR hosted GNSS ZIP files.
* [781](https://github.com/dbekaert/RAiDER/pull/781) - In the combine workflow, accurately pass and write out matching midnight datetimes.
* [775](https://github.com/dbekaert/RAiDER/pull/775) - Fixed bug in managing longitude conventions for GNSS download bounding box input.
* [774](https://github.com/dbekaert/RAiDER/pull/774) - Fixed inconsistent Lat/Lon mapping in combine workflow which leads to localtime matching problems.
* [773](https://github.com/dbekaert/RAiDER/pull/773) - Fixed bug with loading metadata in the stats workflow when replotting data.
* [772](https://github.com/dbekaert/RAiDER/pull/772) - For GNSS download, pull in new IGS20 processed data which is being supported in forward processing mode.

### Changed
* [822](https://github.com/dbekaert/RAiDER/pull/822) - Height datums are now explicit. Heights previously flowed into weather-model sampling unconverted, silently treating every source as geoid; each source is now kept in its own datum -- ellipsoidal for GNSS positions and ISCE geometry rasters, geoid for GLO-30 DEMs -- and converted only where a consumer needs the other. **Behaviour changes for existing inputs:**
  * Two new `height_group` options name the datums explicitly: `height_datum` for the query points (a station file's `Hgt_m` column), defaulting to `ellipsoidal` since that is what GNSS positions carry; and `dem_height_datum` for any DEM whether downloaded or supplied via `dem`, defaulting to `geoid`, the native datum of GLO-30, SRTM and anything RAiDER fetches itself. Both accept `'geoid'` or `'ellipsoidal'`. An unlabelled `Hgt_m` column is now read as ellipsoidal and converted, so a file holding MSL heights must say `height_datum: geoid`. Note `write_yaml` merges only the top level of a config, so one supplying its own `height_group` must spell these keys out.
  * `StationFile.readZ()` writes an authoritative `Hgt_datum` column when it fills heights from a DEM, so a file RAiDER wrote can't later be misread.
  * `StationFile` takes `height_datum` and `dem_height_datum`; `RasterRDR` and `GeocodedFile` take `dem_height_datum`; `readZ()` takes `geoid_heights: bool = False` across all three.
  * `LOS.setPoints()`'s third parameter is renamed `heights` -> `ellipsoidal_heights`. The old keyword still works for one release and emits a `DeprecationWarning`.
  * `RasterRDR`'s `hgt_file` is treated as ellipsoidal, per the ISCE convention it reads; a DEM it downloads instead is geoid, so the two branches now convert differently.
  * A cached DEM without a `RAIDER_HEIGHT_DATUM` tag is discarded and re-downloaded rather than reused. One written by an earlier RAiDER holds ellipsoidal heights, so reinterpreting it as geoid would move every height by the geoid undulation from an otherwise unchanged config. A DEM supplied through `dem` is never second-guessed this way -- it carries no tag by definition and its datum comes from `dem_height_datum`.
  * `download_dem` keeps GLO-30 on its native geoid (`dst_ellipsoidal_height=False`) rather than converting to ellipsoidal, so DEM heights reach weather-model sampling in the datum it already uses, converting nothing.
  * The `pyproj` floor rises to `3.1.0`, which the new height transforms need for `pyproj.network` and `Transformer.to_proj4()`.
  * **Not fixed here:** the cube path still mixes datums. `_build_cube_ray` feeds the cube's z-levels to ECEF ray geometry as ellipsoidal heights, while the zenith path interpolates those same levels against the geoid-referenced weather model, and `calcDelaysGUNW` supplies them from GUNW `heightsMeta`. The `z` attribute is therefore written per path -- `height above geoid` for the zenith and projected cubes, `height above ellipsoid` for ray-traced ones -- rather than asserting one convention for both. Pre-existing, and tracked separately.
* [822](https://github.com/dbekaert/RAiDER/pull/822) - Regenerated the three processed ERA-5 test fixtures under `test/weather_files` from raw model-level data, so they carry the half-level pressure of [826](https://github.com/dbekaert/RAiDER/pull/826) and are written by the current pipeline end to end. [816](https://github.com/dbekaert/RAiDER/pull/816) had recomputed only their derived `wet`/`hydro` cubes from stored `t`/`p`/`e`, so the stored pressure still predated #826, and `test_intersect`/`test_slant` passed only because `WeatherModel.load()` returns early when a processed file exists. The raw inputs are the 2023 CDS downloads the fixtures were cut from (the LA one recovered from 5f5d3807, since the tracked `ERA-5_2020_01_30_T13_52_45.nc` now covers Mexico), rewritten into the layout `ECMWF.fetch` produces today with the full model-level geopotential from `calcgeoh`. Reprocessing them with the pre-#826 code leaves `t` bit-identical to the #826 output and moves the goldens only 1.6-2.6 mm; the pressure fix then raises them by 43.6 mm (`test_gnss_intersect`, TORP ZTD 2.332483 -> 2.377665 m), 43.2 mm (`test_slant_proj`) and 55.0 mm (`test_ray_tracing`, slant).
* [816](https://github.com/dbekaert/RAiDER/pull/816) - Integrate refractivity by exact quadrature of a shape-preserving (PCHIP) reconstruction rather than the trapezoid rule. Refractivity is convex in height, so the trapezoid rule overestimates the delay; on the coarse 32-level pressure-level grid this reduces the mean absolute ZTD error from 8.9 mm to 2.1 mm, validated against the 145-level native grid on ERA-5 across three climate regimes (596 grid columns over equatorial Brazil, subtropical Mexico and arctic Alaska). The improvement is climate-dependent -- 12x in dry arctic columns, 4x in the subtropics, but only 1.6x in the wet equatorial case, where 32 levels cannot resolve the near-surface water-vapour profile and PCHIP still leaves ~4 mm. The native model-level path is unaffected: at 145 levels both rules agree to 0.32 mm.
* [816](https://github.com/dbekaert/RAiDER/pull/816) - Compute hydrostatic refractivity from virtual temperature (`k1 * P / Tv`) for consistency with the compensated wet coefficient `k2' = k2 - k1*Rd/Rv`; the previous `k1 * P / T` form double-counted ~2% of the wet delay. This lowers the total delay by roughly 2% of the zenith wet delay (a few mm in typical conditions), so absolute delays change for every weather model, not just the hydrostatic/wet split.
* [816](https://github.com/dbekaert/RAiDER/pull/816) - Regenerated the processed weather-model test fixtures so their stored `wet`, `hydro`, `wet_total` and `hydro_total` cubes match the new refractivity and quadrature, and updated the affected golden delay values. Note that the ray-traced path still integrates the trapezoid reconstruction, so ray-traced and zenith outputs now differ by roughly 9 mm on pressure-level models; see [817](https://github.com/dbekaert/RAiDER/issues/817).
* [810](https://github.com/dbekaert/RAiDER/pull/810) - Request all dates in a single CDS API call when pulling ERA-5 model levels, rather than one request per date. Pressure-level data is still fetched one request per date: MARS rejects more than one date per month in a `reanalysis-era5-pressure-levels` request.
  * Read pressure-level data from the `reanalysis-era5-pressure-levels` archive, selectable via the new optional `weather_model_levels` config key (`ml`/`model` or `pl`/`pressure`), also exposed as `calcDelaysGUNW --model-levels` and documented in the example templates.
  * Fixed `_load_pressure_level` axis handling: `z` was flipped on the level axis while `t`/`q` were flipped on the latitude axis, so heights were mirrored relative to the meteorology. Axis order is now normalised by dimension name and all cubes are flipped together.
  * Fixed `HRES.load_weather` calling the non-existent `_load_pressure_levels` (plural), which raised `AttributeError` for every HRES pressure-level run.
  * Send `product_type: reanalysis` with pressure-level requests, which the `reanalysis-era5-pressure-levels` dataset requires.
  * Record the units of `z` in the raw files RAiDER writes, so `_load_pressure_level` no longer has to infer geopotential from geopotential height by magnitude. The old threshold (100,000 m**2 s**-2, about 10 km) misread any request whose levels all sat below that.
  * Add unit tests covering the ECMWF/ERA-5 download, batching, level-type selection and geopotential paths.
  * `raider.py` no longer aborts a multi-date run on the first date with no usable weather model data. Each date that fails is recorded and the run continues; `NoWeatherModelData` is raised after the loop only if *every* requested date failed. A run whose dates all fail therefore still errors, but one bad date in a stack no longer discards the good ones.
  * `raiderDownloadGNSS.py` now rejects a `-b`/`--bounding_box` given in the `[0, 360]` longitude convention before any network access, rather than after downloading the UNR station holdings. The check itself is unchanged -- `filterToBBox` already applied it -- only its timing.
* [809](https://github.com/dbekaert/RAiDER/pull/809) - Update `raiderCombine.py` to add a `Datetime` column on-the-fly. Previously running `raiderDownloadGNSS.py` and then `raiderCombine.py` directly after could fail. `readZTDFile` now builds the column from a `Date` column (optionally with a `times` seconds-of-day column), an existing `Datetime` column, or a `YYYYMMDDTHHMMSS` timestamp in the filename, in that order, and raises an explanatory error naming the columns it did find when none of those are available. The filename fallback stamps every row with a single timestamp and now logs a warning saying so.
  * `Lat`/`Lon`/`Hgt_m` are backfilled into the GNSS frame from the RAiDER delay file, keyed on station ID, for GNSS ZTD files that carry no station coordinates.
  * The workflow now aborts with an explanatory error when the RAiDER and GNSS files share no common observations, rather than passing empty frames into the per-station variance analysis and failing later with a `KeyError` on a column that was never created.
* [808](https://github.com/dbekaert/RAiDER/pull/808) - Use `xarray.open_dataset` instead of `load_dataset` for memory efficiency, and guard weather-model file reads with explicit error handling so that datasets are always closed. Dropped the redundant full-cube `shutil.copy` from the ECMWF model-level download, and added regression tests covering the layout contract between `ECMWF._get_from_cds` and `ECMWF._makeDataCubes`.
* [791](https://github.com/dbekaert/RAiDER/pull/791) - Updated warning message to reflect the number of dropped stations due to NaN values, and adjust logging lines for `raiderCombine.py` workflow such that every message is not a warning.
* [788](https://github.com/dbekaert/RAiDER/pull/788) - Streamlined the logic for handling stations where σ_model² < 0, specifically by default such cases are set to nan, but a user may clamp σ_model² to 0 instead by specifying the `--no-allow-nan` for `raiderCombine.py`.

### Added
* [833](https://github.com/dbekaert/RAiDER/pull/833) - Added tests to `test/test_processWM.py` to bring test coverage of `processWM.py` to 100%, formatted and linted `processWM.py` with ruff, and removed the unused and broken `_weather_model_debug` function.
* [832](https://github.com/dbekaert/RAiDER/pull/832) - Added `test/test_aws.py` to bring test coverage of `aws.py` to 100%, and formatted and linted `aws.py` with ruff.
* [792](https://github.com/dbekaert/RAiDER/pull/792) - Added temporal subsetting to `raiderCombine.py` workflow to more seamlessly support annual statistical analyses.
* [790](https://github.com/dbekaert/RAiDER/pull/790) - Added a test in `test_interpolator.py` to put test coverage to 100% and linted file.
* [789](https://github.com/dbekaert/RAiDER/pull/789) - Introduce `min_pct_days` option to filter stations based on global days percentage.
* [788](https://github.com/dbekaert/RAiDER/pull/788) - Updated `variance_analysis` function to include global date tracking parameters and modified datetime handling for station start and end dates.
* [784](https://github.com/dbekaert/RAiDER/pull/784) - Added support to compute and pass weather model uncertainty in `raiderCombine.py` and `raiderStats.py` workflow.
* [771](https://github.com/dbekaert/RAiDER/pull/771) - Support in concatenation script to pass wildcard for `--raiderDir` and `--gnssDir` added back in.

## [0.6.0]
### Removed
* [764](https://github.com/dbekaert/RAiDER/pull/764) - Removed Python 3.8 support. Python 3.9 is now the minimum version officially required to run RAiDER.
* [753](https://github.com/dbekaert/RAiDER/pull/753) - Removed support for ERA-Interim.

### Changed
* [743](https://github.com/dbekaert/RAiDER/pull/743) - Switched from HTTPS to DAP4 for retrieving MERRA2 data, and suppressed a warning for using DAP4 for GMAO data where doing so is not possible.

### Fixed
* [765](https://github.com/dbekaert/RAiDER/pull/765) - Fixed a dead link to "Installing from Source" in the ReadMe.
* [759](https://github.com/dbekaert/RAiDER/pull/759) - Added a `browse` S3 tag for `.png` files when uploaded to AWS.
* [751](https://github.com/dbekaert/RAiDER/pull/751) - Fixed ERA-5 interface for a change to its API that requires pressure variables to be requested separately from temperature and humidity.
* [741](https://github.com/dbekaert/RAiDER/pull/741) - Updated mamba setup commands in CircleCI for mamba 2.0.0.
* [738](https://github.com/dbekaert/RAiDER/pull/738) - Resolved an InsecureRequestWarning when fetching data through CDS, such as for ERA5.
* [734](https://github.com/dbekaert/RAiDER/pull/734) - Resolved a deprecation warning from Rasterio about the use of `statistics()`.
* [733](https://github.com/dbekaert/RAiDER/pull/733) - Fixed coverage reports being generated for incorrect directories.
* [732](https://github.com/dbekaert/RAiDER/pull/732) - Updated `hrrr.py` to resolve a deprecation warning about `unary_union`.
* [731](https://github.com/dbekaert/RAiDER/pull/731) - Fixed fetch routine for GMAO.

### Added
* [762](https://github.com/dbekaert/RAiDER/pull/762) - Added lockfiles through conda-lock to the repo, documentation, and CircleCI runners.
* [761](https://github.com/dbekaert/RAiDER/pull/761) - Added Python 3.13 support.
* [747](https://github.com/dbekaert/RAiDER/pull/747) - Added support for run config time format `%H:%M:%S` (without quotes).
* [746](https://github.com/dbekaert/RAiDER/pull/746) - Added support for numpy v2.
* [725](https://github.com/dbekaert/RAiDER/pull/725) - Added rules to ignore all test artifacts in git.
* [728](https://github.com/dbekaert/RAiDER/pull/728) - Added downloader tests for HRES, GMAO, and MERRA2.
* [726](https://github.com/dbekaert/RAiDER/pull/726) - Updated code and documentation for changes to the CDS API.

## [0.5.5]
### Changed
* `RAiDER.s1_orbits` now uses the `s1_orbits` package to retrieve orbit files from AWS, rather than using `hyp3lib`
  to retrieve orbit files from ASF and CDSE.
* RAiDER no longer requires a `dataspace.copernicus.eu` .netrc entry or the `ESA_USERNAME`/`ESA_PASSWORD` environment variables.

### Fixed
* [721](https://github.com/dbekaert/RAiDER/pull/721) - Fixed bug mixing station_delay_mean and station_delay_median
* [715](https://github.com/dbekaert/RAiDER/pull/715) - Fixed the coverage test Github action and a timing issue with raiderCombine
* [719](https://github.com/dbekaert/RAiDER/pull/719) - Fixed the automatic switch to HRRR-AK based on bounding box when generic HRRR is specified as the weather model
* [720](https://github.com/dbekaert/RAiDER/pull/720) - Bug-fix to properly pass expected `user_title` argument through raiderStats function.

## [0.5.4]
### Changed
* [701](https://github.com/dbekaert/RAiDER/pull/701) - Fixed a few path typos and handle some edge cases, add unit tests, lint project
* [672](https://github.com/dbekaert/RAiDER/pull/672) - Linted the project with `ruff`.
* [683](https://github.com/dbekaert/RAiDER/pull/683) - Fixed a naive datetime and added default template to template generation argument
* `prepFromGunw.check_weather_model_availability` now returns `False` for HRRR when outside the CONUS or AK coverage areas, rather than raising `ValueError`.
  As a result, HRRR jobs run via HyP3 for GUNWs outside HRRR coverage will exit successfully without making any changes to the GUNW. 

### Fixed
* [700](https://github.com/dbekaert/RAiDER/pull/700) - Fixed a few path typos and handle some edge cases
* [679](https://github.com/dbekaert/RAiDER/pull/679) - Fixed a bug causing test_updateTrue to falsely pass.
* [685](https://github.com/dbekaert/RAiDER/pull/679) - Fixed a global bbox bug in checkContainment
* Pinned to `herbie-data<2025.2.1` to address failing HRRR AK tests introduced with the 2025.2.1 release on 2025-02-18.

## [0.5.3]
### Fixed
* Updates dem-stitcher to 2.5.8 to ensure new (ARIA-managed) url for reading the Geoid EGM 2008. See this [issue](https://github.com/ACCESS-Cloud-Based-InSAR/dem-stitcher/issues/96).
* [674](https://github.com/dbekaert/RAiDER/pull/674#issue-2412467565) - Update tests to get rid of extra files created when running tests.

## [0.5.2]
### Changed
* [627](https://github.com/dbekaert/RAiDER/pull/627) - Made Python datetimes timezone-aware and added unit tests and bug fixes.
* [651](https://github.com/dbekaert/RAiDER/pull/651) - Removed use of deprecated argument to `pandas.read_csv`.
* [652](https://github.com/dbekaert/RAiDER/pull/652) - Changed the behavior of `RAiDER.models.credentials.check_api` to not overwrite the user's API credential files.
* [656](https://github.com/dbekaert/RAiDER/pull/656) - Example run configuration files available through `raider.py --generate_config <example_name>`.
* [657](https://github.com/dbekaert/RAiDER/pull/657) - Fixed a few typos in `README.md`.
* [658](https://github.com/dbekaert/RAiDER/pull/658) - Fixed opaque error message if a GUNW file is not produced while HyP3 independently against a previous INSAR_ISCE.
* [661](https://github.com/dbekaert/RAiDER/pull/661) - Fixed bug in raiderDownloadGNSS, removed call to scipy.sum, and added unit tests.
* [662](https://github.com/dbekaert/RAiDER/pull/662) - Bumped dem-stitcher to >= v2.5.6, which updates the URL for reading the Geoid EGM 2008.
* [669](https://github.com/dbekaert/RAiDER/pull/669) - Fixed test name collision (test_writeArrayToRaster).

## [0.5.1]
### Changed
* Use hyp3-lib v3* to download orbits to be able to distribute load across ESA and ASF. Can be easily swapped out for `sentineleof` in future release.

## [0.5.0]
### Added
* A `--input-bucket-prefix` argument to `calcDelaysGUNW` which will allow RAiDER to process ARIA GUNW products under one prefix and upload the final products to another prefix provided by the `--bucket-prefix` argument.
### Fixed
* [613](https://github.com/dbekaert/RAiDER/issues/613) - ensure NASA Earthdata credentials for downloading orbits from ASF
* [634](https://github.com/dbekaert/RAiDER/issues/634) - download orbits from ASF before trying ESA
* [630](https://github.com/dbekaert/RAiDER/pull/630) - use correct model name so (hrrr-ak) in azimuth_timing_grid
* [620](https://github.com/dbekaert/RAiDER/issues/620) - Fix MERRA-2 access because API was updated


## [0.4.7]
### Fixed
* [617](https://github.com/dbekaert/RAiDER/issues/617) - RAiDER created `.netrc` is too permissive
* [622](https://github.com/dbekaert/RAiDER/issues/617) - RAiDER's call to sentineleof needs to have missions and times have same length.

## [0.4.6]

### Added
* Added check for intermediate grid creation in _get_delays_on_cube
* Adds an `s1_orbits.py` module which includes:
  * `get_orbits_from_slc_ids` to download the associated orbit files for a list of Sentinel-1 SLC IDs
  * `ensure_orbit_credentials` to ensure ESA CSDE credentials have been provides to download orbit files. This should be called before `sentineleof` is used to download orbits.
* Adds a `setup_from_env` function to `models/credentials.py` which will pull *all* credentials needed for acquiring weather model data from environment variables and ensure the correct config file is written. This makes setting up credentials in CI pipelines significantly easier

### Changed
* `sentineleof` upgraded to version 0.9.5 or later to (a) fetch orbits from ESA CDSE and (b) ensure that if CDSE fetch fails, code resorts to ASF orbit repository

### Fixes
* RAiDER is now tested on Python version 3.9-3.12
* All typehints are now Python 3.9 compatible
* [607](https://github.com/dbekaert/RAiDER/issues/607): Python entrypoint loading is now compatible with Python 3.12
* [610](https://github.com/dbekaert/RAiDER/issues/610): Sentinel-1 orbit availability due to ESA migrating Sentinel-1 orbit files from Copernicus Open Access Hub (Scihub) to the new  Copernicus Data Space Ecosystem (CDSE)
* make weather file directory when it doesn't exist
* Ensures the `models/data/alaska.geojson.zip` file is packaged when building from the source tarball
* Make ISCE3 an optional dependency in `s1_azimuth_timing.py`
+ Added unit tests and removed unused and depracated functions

### Removed
* `hyp3lib`, which was only used for downloading orbit fies, has been removed in favor of `sentineleof`

## [0.4.5]

### Fixes
* [#583](https://github.com/dbekaert/RAiDER/issues/583): it appears that since the issues with geo2rdr cropped up during our processing campaign, there has been a new release of ISCE3 that resolves these failures with `geo2rdr` and the time interpolation that uses this ISCE3 routine.
* [#584](https://github.com/dbekaert/RAiDER/issues/584): failed Raider step function in hyp3 job submission when HRRR model times are not available (even within the valid model range) - to resolve, we check availability of files when delay workflow called with a) azimuth_grid_interpolation and b) input to workflow is GUNW. If weather model files are unavailable and the GUNW is on s3, do nothing to GUNW (i.e. do not add tropo delay) and exit successfully. If weather model files are unavailable and the GUNW is on local disk, raise `ValueError`
* [#587](https://github.com/dbekaert/RAiDER/issues/587): similar to 584 except added here to the mix is control flow in RAiDER.py passes over numerous exceptions in workflow. This is fixed identically as above.
* [#596](https://github.com/dbekaert/RAiDER/issues/596): the "prefix" for aws does not include the final netcdf file name, just the sub-directories in the bucket and therefore extra logic must be added to determine the GUNW netcdf file name (and the assocaited reference/secondary dates). We proceed by downloading the data which is needed regardless. Tests are updated.

### Removed
* Removes `update` option (either `True` or `False`) from calcGUNW workflow which asks whether the GUNW should be updated or not. In existing code, it was not being used/applied, i.e. previous workflow always updated GUNW. Removed input arguments related from respective functions so that it can be updated later.

### Added
* Allow for Hyp3 GUNW workflow with HRRR (i.e. specifying a gunw path in s3) to successfully exit if any of the HRRR model times required for `azimuth-time-grid` interpolation (which is default interpolatin method) are not available when using bucket inputs (i.e. only on the cloud)
* For GUNW workflow, when model is HRRR, azimuth_time_grid interpolation used, and using a local GUNW, if requisite weather model files are not available for  raise a ValueError (before processing)
* Raise a value error if non-unique dates are given in the function `get_inverse_weights_for_dates` in `s1_azimuth_timing.py` 
* Added metadata provenance for each delay layer that is included in GUNW and the cube workflow generally in `calcDelays` including:
   * `model_times_used` - the weather models used and interpolated for the delay calculation
   * `interpolation_method` - whether `none`, `center_time`, or `azimuth_time_grid` methods were used - see description in `calcDelayGUNW`
   * `scene_center_time` - the center time in which the associated SAR image was acquired
* Stages GMAO data for GUNW testing of correct dataset update i.e. in the test `test_GUNW_dataset_update`.
* Stages HRRR data for `test_HRRR_ztd` test.
* Ensures ISCE3 is `>=0.15.0`
* Uses correct HyP3 S3 prefix conventions and filename suffix within test patches to improve readability of what tests are mocking (see comments in #597).

### Changed
* Get only 2 or 3 model times required for azimuth-time-interpolation (previously obtained all 3 as it was easier to implement) - this ensures slightly less failures associated with HRRR availability. Importantly, if a acquisition time occurs during a model time, then we order by distance to the reference time and how early it occurs (so earlier times come first if two times are equidistant to the aquisition time).
* Made test names in `test_GUNW.py` more descriptive
* Numpy docstrings and general linting to modified function including removing variables that were not being accessed
* hrrr_download to ensure that `hybrid` coordinate is obtained regardless how herbie returns datacubes and ensures test_HRRR_ztd passes consistently
   * Remove the command line call in `test_HRRR_ztd.py` and call using the python mock up of CLI for better error handling and data mocking.
* Return xarray.Dataset types for RAiDER.calcGUNW.tropo_gunw_slc and RAiDER.raider.calcDelayGUNW for easier inspection and testing
* Fixes tests for checking availability of HRRR due Issue #596 (above).

## [0.4.4]
* For s1-azimuth-time interpolation, overlapping orbits when one orbit does not cover entire GUNW product errors out. We now ensure state-vectors are both unique and in order before creating a orbit object in ISCE3.

## [0.4.3]
+ Bug fixes, unit tests, docstrings
+ Prevent ray tracing integration from occuring at exactly top of weather model
+ Properly expose z_ref (max integration height) parameter, and dont allow higher than weather model
+ Min version for sentineleof for obtaining restituted orbits.
+ Rename datetime columns and convert from strings for GNSS workflow
+ Use native model levels in HRRR which extend up to 2 hPa as opposed to 50 hPa in pressure levels
+ Update tests to account for different interpolation scheme
+ Dont error out when the weather model contains nan values (HRRR)
+ Fix bug in fillna3D for NaNs at elevations higher than present in the weather model
+ write delays even if they contain nans
+ check that the aoi is contained within HRRR extent
+ streamline some unit tests to remove downloading
+ move the ray building out of the _build_cube_ray and into its own function for cleaner testing
+ update the tests to use the new build_ray function
+ If the processed weather file exists use it; otherwise check if raw exists and covers study area; otherwise download new
+ Update the integration height for raytracing from 50 km to 80 km
+ Reinstate test 3 (slant proj and ray trace), remove unused calls with ZREF
+ Add buffer to W/E for ERA5
+ refactor imports to allow for a cleaner raider-base
+ Add buffer to HRES when downloading as with the other models
+ Refactor to pass a weather file directly to fetch
+ Update staged weather models to reflect update to aligned grid
+ Correctly pass buffered bounds when aligning grid
+ Check the valid bounds prior to starting and use HRRR-AK if its correct so that rounding times to obtain data at are correctly fed to Herbie
+ Update test_intersect to already existing weather model files 
+ Replace the real weather model files used for the synthetic test with the correct ones (bounding box changed slightly)
+ Update test_scenerio_1 to match golden data by selecting a grid by lat/lon rather than indices
+ Adjust the buffering to account for grid spacing
+ Update ERA5 model coordinates to reflect changes in support of HRRR
+ Re-work the HRRR weather model to use herbie (https://github.com/blaylockbk/Herbie) for weather model access. HRRR conus and Alaska validation periods are respectively 2016-7-15 and 2018-7-13 onwards.
+ minor bug fixes and unit test updates
+ add log file write location as a top-level command-line option and within Python as a user-specified option
+ account for grid spacing impact on bounding box before downloading weather model
+ update the GUNW test to account for change in grid spacing on affine transform
+ add CLI for the old processDelayFiles script and rename to raiderCombine
+ Fix gridding bug in accessing HRRR-AK 
+ misc clean-up
+ Specify unbuffered python output in the docker entrypoint script using `python -um RAiDER.cli ...` whose `__main__.py` is the desired entrypoint.
+ For the GUNW workflow uses azimuth time interpolation using ISCE3 geo2rdr (see [here](https://github.com/ACCESS-Cloud-Based-InSAR/s1_azimuth_time_grid)).
    - Updates `interpolate_time` options to: `'none'` (formerly `False`), `'center_time'` (formerly `True` and `default`), and `azimuth_time_grid` (not implemented previously)
+ Series of bug-fixes/compatibility updates with stats class: 
    + Inconsistent definition of index IDs, which leads to key errors as so when querying the grid space for valid data points
    + Turn off default behavior of plotting minor ticks on colorbars, which translates to unreadable plots especially when scientific notation is involved
    + Assign valid geotrans to output tif files used for replotting/dedup.
    + Properly load existing grids for replotting runs. Before the program crashed as single bands were incorrectly being read as cubes.
    + Update in pandas not backwards compatible with original conditional logic. Specifically, conditions like `(not self.df['Date'].dt.is_leap_year)` replaced with `(self.df['Date'].dt.is_leap_year is False)`
+ add unit tests for the hydro and two pieces of wet equation
+ bump  bottom/top height of user requested levels by ~1mm during ray tracing to ensure interpolation works
+ ensure directories for storage are written
+ fix bug in writing delays for station files
+ Force lat/lon/hgt to float32 so that they line up correctly in stitching
+ Add two stage buffer;
    + first pad user bounding box such that a 3D cube is generated that at min covers user area of interest.
    + then if ray tracing is used, pad the downloaded model in look direction. Assumes look angle is fixed increases with latitude.
+ Update and convert user given AOI to weather model projection (except for HRRR)
+ Clean up error messagse, skip date if temporal interpolation fails
+ Update valid range for ERA5 (current date - 3 months) & ERA5T
+ Temporal interpolation of delays if the requested datetime is more than _THRESHOLD_SECONDS away from the closest weather model available time and `interpolate_time = True` (default behavior)
+ Add assert statement to raise error if the delay cube for each SAR date in a GUNW IFG is not written
+ Verify some constants / equations and remove the comments questioning them
+ Relocate the time resolution of wmodels to one spot
+ Skip test_scenario_3 until a new golden dataset is created
+ Update environment with scipy version minimum and requiring pybind11 (the latter for Apple ARM64 with rosetta2)
+ For GUNW entrypoint and associated workflow, update json metadata when bucket argument is provided to include `weather_model` key with value being a list.
   - A GUNW is downloaded from a bucket prefix with netcdf, json, and png whose name is the <GUNW_ID>. We download the json and update it to be consistent with ASF DAAC schema (link: https://github.com/asfadmin/grfn-ingest/blob/test/verify/src/metadata_schema.json)
+ For the GUNW workflow:
   - Updated GUNW workflow to expose input arguments (usually passed through command line options) within the python function for testing
   - Include integration test of HRRR for GUNW workflow
   - Test the json write (do not test s3 upload/download) in that it conforms to the DAAC ingest schema correctly - we add a weather model field to the metadata in this workflow
   - Removed comments in GUNW test suite that were left during previous development
   - If a bucket is provided and the GUNWs reference or secondary scenes are not in the valid range, we do nothing - this is to ensure that GUNWs can still be delivered to the DAAC without painful operator (i.e. person submitting to the hyp3 API) book-keeping

## [0.4.2]

### New/Updated Features
+ `prepFromGUNW` reads the date/time from the SLCs rather than the GUNW filename
+ `calcDelaysGUNW` allows processing with any supported weather model as listed in [`RAiDER.models.allowed.ALLOWED_MODELS`](https://github.com/dbekaert/RAiDER/blob/dev/tools/RAiDER/models/allowed.py).
+ Removed NCMR removed from supported model list till re-tested
+ `credentials` looks for weather model API credentials RC_file hidden file, and creates it if it does not exists
+ Isolate ISCE3 imports to only those functions that need it.
+ Small bugfixes and updates to docstrings
+ Only orbit file is used (even if multiple specified) to minimize errors and ensure consistency over region
+ GUNW packaging is restructed to store SLC (ref and sec) wet and tropo delays rather than the differential
+ padding made consistent throughout and default arguments reduced (manually update in test_losreader)

## [0.4.1]

### New/Updated Features
+ Reorder target points for intersection
+ Use exact coordinates of DEM to interpolate heights to target lat/lons
+ Support DEM interpolation to station file
+ Implement end-to-end test for intersection of cube with lat/lon files
+ Implement end-to-end test for calculation at stations delay
+ Update AOI to store the output directory so DEM is written to right place
+ `calcDelaysGUNW` will optionally download a GUNW product from AWS S3, process it, and upload a new version of the GUNW product in-place with the tropospheric correction layers added so that RAiDER can be used in ARIA GUNW production via HyP3. **Importantly**, tropospheric correction of GUNW products is still being activitely developed; this workflow, as well as the correction itself, is subject to change.

### Fixed
+ Package data is more explicitly handled so that it is included in the conda-forge build; see [#467](https://github.com/dbekaert/RAiDER/pull/467)

## [0.4.0]

Adding of new GUNW support to RAiDER. This is an interface delivery allowing for subsequent integration into HYP3 (input/output parsing is not expected to change; computed data is not yet verified).

### New/Updated Features
+ Working GUNW entry point in workflow for raider.py
+ Ability to parse a GUNW to workflows from which all required RAiDER information is extracted (e.g. dates, UTC, orbit, bbox, look direction, wavelength) with an option to specify weather model (those already supported by RAiDER) and ability to squeeze in the derived output into the original GUNW product.
+ Delays for GUNW are calculated in RAiDER using the ray-tracing option specifying bbox (GUNW driven), a hardcoded lateral posting (0.05º for HRRR and 0.1º for others),  fixed vertical height levels, using an different orbit file for  secondary and master.
     - The hard-coded heights and posting will be refined per model and to ensure stitching abilities in ARIA-tools.
     - The orbit should be refined to not change between secondary and reference to avoid issues. See https://github.com/dbekaert/RAiDER/discussions/435#discussioncomment-4392665
+ Bug fix for raider.py "date" input argument when multiple dates are requested (i.e. support of requesting two dates or two dates with a sampling).
+ Add unit test for date input argument checking (single day, two dates, two dates with samples)
+ Write the diagnostic weather model files to the 'output_directory' rather than PWD
+ Fix for incorrectly written hard-cored projection embedded in the computed output data
+ Allow for multiple orbits files/dates to be used for slant:projection
+ correctly pass llh to lla_to_ecef function for slant:projection
    ++ verified this doesnt change anything
+ removed deprecated ray projection functionality
+ added 1º buffer for zenith and projected (already done for ray tracing)
+ differential delay is rounded to model-dependent nearest hour
+ version 1c hardcoded into the updated GUNW

### Added dependencies for:
+ sentinelof: used to fetch the orbit for GUNW
+ rioxarray: used for reading rasters with xarray

### Not implemented / supported in this release### Not implemented / supported in this release
+ no temporal interpolation
+ no refined model specific hardcoded spacing and heights
+ no ability for single orbit Interferometric calculation
+ no verification of results

## [0.3.1]
Fixes some missing imports and typing statements

## [0.3.0]
RAiDER package was refactored to expose the main functionality as a Python library, including the `prepareWeatherModel`
and `tropo_delay` functions, as well as anciliarry functions needed for defining AOIs, look vectors, etc.

### New/Updated Features
+ Python library access to main functions for accessing weather model data and calculating delays
+ Slant delay calculation through projection is supported for cubes with orbit files
+ Upgrade dem-stitcher to [`>=2.3.1`](https://github.com/ACCESS-Cloud-Based-InSAR/dem-stitcher/blob/dev/CHANGELOG.md#231) so that the updated urls for the GLO-30 DEM are used.
+ `raider.py ++calcDelaysGUNW GUNWFILE` is enabled as a placeholder only.
+ Upgraded ISCE3 to `>=v0.9.0` to fix a conda build issue as described in [#425](https://github.com/dbekaert/RAiDER/issues/425)
+ Allow user to specify --download_only or download_only=True in the configure file
+ Added documentation for the Python library interface.
+ Added some unit tests.
+ Fixed some bugs and tweaked the CLI.
+ Added unit tests, docstrings, initial API reference
+ __main__ file to allow calls to different functionality. `raider.py ++process downloadGNSS ...` can now perform the functionality of `raiderDownloadGNSS.py ...



## [0.2.0]

RAiDER package was refactored to use a configure file (yaml) to parse parameters. In addition, ocker container images
are provided with all the necessary dependencies pre-installed. Various models were tested for consistency
(others were disabled for the time being) with propagation delays computation support for zenith, and slant through
ray-tracing using orbit file. Modules were restructured for computational performance improvement.

This release is the initial release to the NISAR ADT for supporting the generation of the stratospheric ancillary
correction using HRES model.

### New/Updated Features
+ Supported for models (verified)
   - ECWMF: HRES, ERA5, and ERA5T access verified and tested
   - NASA GSFC: GMAO access fix for PYDAP changes
   - NOAA: HRRR access through AWS S3 bucket (using [Herbie](https://github.com/blaylockbk/Herbie)) and correction on
     incorrect loading of the pressure.
   - NCMR: not tested
   - Other models are currently disabled (MERRA-2, WRF, ERA-I)
+ Two flavors for computing propagation delays
   - Zenith delays
   - Slant delays through ray-tracing (supported through orbit file)
+ Refactoring and computational improvements for delay computation
   - Better organized for individual function calls
+ When using a pre-existing weather model file, raise a warning instead of an error when the existing weather model
  doesn't cover the entire AOI.
+ Support for delay outputs at
   - 2D coordinate list (x,y) for a user-defined height or at topographic height
   - 2D grid at user-specified output sampling (x,y) and coordinate projection for a user-defined height or by default
     at topographic height
   - 3D cube at weather model grid notes or at user-specified output sampling (x,y,z) and coordinate projection
+  Docker container images are provided with all the necessary dependencies pre-installed. See: <https://github.com/dbekaert/RAiDER/#using-the-docker-image>
+ CLI has changed from `raiderDelay.py` to `raider.py` with options provided through configure file (yaml format).
+ Unit testing for slant ray-tracing
+ RAiDER-Docs documentation updated for changes in RAiDER package

### Not implemented / supported in this release
+ Custom DEMs
+ Pypi (`pip install` capability)
+ Slant delays without an orbit file (e.g. own 2D or 3D LOS files)
+ Conventional slant delays with projection from zenith (e.g. orbit, 2D or 3D LOS files)
+ GUNW product input/output
+ Complete unit test coverage
+ Detailed API documentation
+ Accessing RAiDER as a Python Library.

### Contributors
- Jeremy Maurer
- Brett Buzzanga
- Piyush Agram - _(Descartes Labs)_
- Joseph Kennedy
- Matthew Licari
- David Bekaert

## [0.1.0]

RAiDER release for initial conda channel

### Updates and highlights

+ Zenith and Conventional slant delays on 3D cube
+ intersect with topography to get raster delays
+ initial conda release
+ Bug fixes
+ dem-stitcher for handling dem conversion to ellipsoidal heights

### Contributors

David Bekaert
Jeremy Maurer
Nate Kean

## [0.0.2]

### RAiDER pre-release in support of NISAR troposphere working group
This release includes features in support of the NISAR tropospheric working group recommendations in June 2021. Salient
features include full capabilities for statistical analysis of GNSS ZTD and comparison with weather model ZTD, addition
of the NCMR weather model from ISRO, and unit test suite update.

### Pre-release
- GMAO, MERRA-2, ECMWF - ERA-5, ERA-5T, HRES, HRRR, and NCMR all working models
- Fixed height levels for weather model calculations
- Update tools for statistical analysis and plotting of weather model and GNSS zenith delays
- Unit test suite additions
- Bug fixes

### Team contributions:
David Bekaert
Yang Lei
Simran Sangha
Jeremy Maurer
Charlie Marshak
Brett Buzzanga

## [0.0.1]

### RAiDER pre-release in support of AGU work
This release includes the features in support of the team's 2020 AGU presentation. Salient features include model
download, GNSS ZTD download, ZTD delay calculation at GNSS locations, statistical analysis of the GNSS and model ZTD.
Slant delay and large scale processing in ongoing development.

### Pre-release
- Concurrent download option (tested for GMAO, HRES, ERA5)
- Include download and reader support for historic GMAO (2014-2-20 to 2017-12-01), not support in OpenDap (post 2017-12-01).
- Add support for historic HRES data with 91 model levels (pre-2013-6-26)
- Tools to merge RAiDER GNSS delay files, intersection with GNSS downloaded delays, residual computation
- Ability to re-plot grid analysis on statsPlot without need to re-run analysis.
- Clean up of stats class plotting
- Bug fixes

### Team contributions
Jeremy Maurer
Yang Lei
Simran Sangha
David Bekaert
Brett Buzzanga


## [0.0.0]

### First RAiDER pre-release
Predominant to be used for model download in support of upcoming statistical analysis for NISAR tropospheric noise working group.
Delay calculation and stats class in ongoing development.

### Pre-release
- Download support for HRRR, GMAO, HRES, ERA5, ERAT, MERRA2
- compatible readers for HRRR, GMAO, HRES, ERA5, ERAT, MERRA2, NCUM
- Zenith delay support and draft version for ray-tracing
- support for radar-coordinates, geo-coordinates, native model, and station nodes
- Stats class with GNSS download from UNR
- Stats class for performance evaluation (variogram, correlation, std, bias) with plotting
- Model documentation and first cut of sample Jupyter notebooks

### Team contributions
Jeremy Maurer
Raymond Hogenson
Yang Lei
Rohan Weeden
Simran Sangha
Heresh Fattahi
David Bekaert
