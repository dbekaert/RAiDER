"""Tests for the ERA-5 model-level download post-processing.

`ECMWF._get_from_cds` writes the file that `ECMWF._makeDataCubes` later reads, so
the two have to agree on the layout of the surface fields. Nothing in CI performs
a real CDS retrieval, so these tests stub out `cdsapi.Client` and exercise the
post-processing and the reader against each other.

The layout contract is:

* `t`, `q`, `z` are ``(time, level, lat, lon)`` cubes spanning all model levels
* `lnsp` is a surface field, stored on the first level of the shared level
  axis and NaN on the others; the reader keys on the stored layout and also
  accepts a size-1 level axis of its own, no level axis at all, or the same
  field repeated on every level
* `z_surface` is the downloaded surface geopotential, kept alongside the
  recomputed full-level `z` cube in the same layout as `lnsp`; the reader
  starts the hydrostatic integration from it. Files fetched by v0.6.0 before
  it was stored carry only the full-level cube and fall back, with a warning,
  to the lowest full level; files fetched before v0.6.0 store the surface
  geopotential itself in `z` and are read from it

ERA-5 archives `lnsp` and `z` at model level 1 only, so they have to be
requested separately from `t`/`q`: CDS returns a mixed-level request as separate
files rather than as a single netCDF.
"""

import datetime as dt
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from RAiDER.constants import _g0
from RAiDER.models.era5 import ERA5
from RAiDER.utilFcns import geo_to_ht


NLEV = 137
LATS = np.arange(50.0, 48.9, -0.25)  # descending, as ERA-5 delivers them
LONS = np.arange(9.0, 10.1, 0.25)
NLAT, NLON = len(LATS), len(LONS)

TIME = np.array(['2020-01-01T00:00:00'], dtype='datetime64[ns]')
# A raw file written by RAiDER v0.5.x (grib_to_netcdf output): z and lnsp are the
# downloaded surface fields, on level 1 of the shared level axis and NaN elsewhere.
PRE_V060_RAW = Path(__file__).parent / 'weather_files' / 'ERA-5_2019_11_17_T20_51_58.nc'
SURFACE_PRESSURE = 95_000.0  # Pa
SURFACE_GEOPOTENTIAL = 500.0 * 9.80665  # 500 m, in m^2/s^2


def _t() -> np.ndarray:
    """Temperature decreasing from the surface (level 137) up to the top (level 1)."""
    profile = np.linspace(220.0, 290.0, NLEV)
    return np.broadcast_to(profile[:, np.newaxis, np.newaxis], (NLEV, NLAT, NLON)).copy()


def _q() -> np.ndarray:
    return np.full((NLEV, NLAT, NLON), 1e-3)


def _write_surface_file(path: Path) -> None:
    """Write the lnsp/z response: a single model level (level 1)."""
    lnsp = np.full((NLAT, NLON), np.log(SURFACE_PRESSURE))
    z = np.full((NLAT, NLON), SURFACE_GEOPOTENTIAL)
    xr.Dataset(
        {
            'lnsp': (('valid_time', 'model_level', 'latitude', 'longitude'), lnsp[np.newaxis, np.newaxis]),
            'z': (('valid_time', 'model_level', 'latitude', 'longitude'), z[np.newaxis, np.newaxis]),
        },
        coords={'valid_time': TIME, 'model_level': [1], 'latitude': LATS, 'longitude': LONS},
    ).to_netcdf(path)


def _write_model_level_file(path: Path) -> None:
    """Write the t/q response: all model levels."""
    xr.Dataset(
        {
            't': (('valid_time', 'model_level', 'latitude', 'longitude'), _t()[np.newaxis]),
            'q': (('valid_time', 'model_level', 'latitude', 'longitude'), _q()[np.newaxis]),
        },
        coords={
            'valid_time': TIME,
            'model_level': np.arange(1, NLEV + 1),
            'latitude': LATS,
            'longitude': LONS,
        },
    ).to_netcdf(path)


class MixedLevelRequestError(Exception):
    """Raised when a request mixes surface-only and model-level fields."""


class FakeCDSClient:
    """Stand-in for `cdsapi.Client` that writes synthetic ERA-5 responses.

    Records every request so tests can assert on how the download was split, and
    refuses to serve a request that mixes surface-only and model-level fields,
    which is what CDS does in practice.
    """

    url = 'https://cds.climate.copernicus.eu/api'
    requests: list[list[str]] = []

    def __init__(self, *args, **kwargs) -> None:
        FakeCDSClient.requests = []

    def retrieve(self, dataset: str, params: dict, target) -> None:
        param = sorted(params['param'])
        FakeCDSClient.requests.append(param)

        if param == ['lnsp', 'z']:
            _write_surface_file(Path(target))
        elif param == ['q', 't']:
            _write_model_level_file(Path(target))
        else:
            raise MixedLevelRequestError(
                f'CDS cannot serve {param} as a single netCDF: lnsp and z exist only at '
                'model level 1, so they must be requested separately from t and q.'
            )


@pytest.fixture()
def era5() -> ERA5:
    model = ERA5()
    model.setLevelType('ml')
    # Comfortably inside the synthetic grid, so the mask in _makeDataCubes keeps
    # every point and the shape assertions below are unambiguous.
    model.set_latlon_bounds([49.0, 50.0, 9.0, 10.0])
    return model


@pytest.fixture()
def fetched(era5: ERA5, tmp_path: Path) -> Path:
    out_path = tmp_path / 'ERA-5_2020_01_01_T00_00_00.nc'
    with patch('cdsapi.Client', FakeCDSClient):
        era5._get_from_cds(49.0, 50.0, 9.0, 10.0, dt.datetime(2020, 1, 1), out_path)
    return out_path


def test_surface_and_model_level_fields_are_requested_separately(fetched: Path) -> None:
    assert FakeCDSClient.requests == [['lnsp', 'z'], ['q', 't']]


def test_downloaded_file_is_readable_by_makeDataCubes(era5: ERA5, fetched: Path) -> None:
    """The shapes _load_model_level relies on when it calls _calculategeoh."""
    lats, lons, _, _, t, q, lnsp, z, z_surface = era5._makeDataCubes(fetched)

    assert lnsp.shape == (NLAT, NLON)
    assert t.shape == (NLEV, NLAT, NLON)
    assert q.shape == (NLEV, NLAT, NLON)
    assert z.shape == (NLEV, NLAT, NLON)
    assert z_surface.shape == (NLAT, NLON)
    assert len(lats) == NLAT
    assert len(lons) == NLON


def test_lnsp_round_trips_as_a_surface_field(era5: ERA5, fetched: Path) -> None:
    *_, lnsp, _, _ = era5._makeDataCubes(fetched)

    assert np.all(np.isfinite(lnsp))
    assert np.allclose(np.exp(lnsp), SURFACE_PRESSURE)


def test_z_is_written_as_a_full_model_level_cube(era5: ERA5, fetched: Path) -> None:
    """CDS supplies z at the surface only; _get_from_cds fills in the other levels."""
    *_, z, _ = era5._makeDataCubes(fetched)

    assert np.all(np.isfinite(z))
    # Level 137 is nearest the surface and level 1 is the top of the atmosphere,
    # so geopotential must increase monotonically towards index 0.
    assert np.all(np.diff(z, axis=0) < 0)
    assert np.allclose(z[-1], SURFACE_GEOPOTENTIAL, rtol=0.1)


def test_load_model_level_populates_the_model(era5: ERA5, fetched: Path) -> None:
    """End to end: the downloaded file drives a complete weather model."""
    era5._load_model_level(fetched)

    assert era5._p.shape == era5._t.shape == era5._q.shape == era5._zs.shape
    assert era5._t.shape[:2] == (NLAT, NLON)
    assert np.all(np.isfinite(era5._p))
    # _load_model_level flips everything to run surface-to-top.
    assert np.all(np.diff(era5._zs, axis=2) > 0)


def test_z_surface_round_trips_as_a_surface_field(era5: ERA5, fetched: Path) -> None:
    """The downloaded surface geopotential survives the post-processing unchanged."""
    with xr.open_dataset(fetched) as ds:
        # on-disk layout: aligned on the level coordinate, like lnsp
        assert ds['z_surface'].dims == ('valid_time', 'sfc_level', 'latitude', 'longitude')
        assert ds['z_surface'].sizes['sfc_level'] == 1

    *_, z_surface = era5._makeDataCubes(fetched)

    assert z_surface is not None
    assert np.array_equal(z_surface, np.full((NLAT, NLON), SURFACE_GEOPOTENTIAL))


def test_z_surface_without_level_axis_is_read(era5: ERA5, fetched: Path, tmp_path: Path) -> None:
    """A 2D (lat, lon) z_surface is unambiguous and read as-is.

    The fetch writes z_surface aligned on the level axis, but the reader keys
    on the stored layout rather than on who wrote the file, so a surface field
    with no level axis is recovered just the same.
    """
    no_axis_path = tmp_path / 'z_surface_no_level_axis.nc'
    with xr.open_dataset(fetched) as ds:
        ds = ds.drop_vars('z_surface')
        ds['z_surface'] = (
            ('latitude', 'longitude'),
            np.full((NLAT, NLON), SURFACE_GEOPOTENTIAL),
        )
        ds.to_netcdf(no_axis_path)

    *_, z_surface = era5._makeDataCubes(no_axis_path)
    assert np.array_equal(z_surface, np.full((NLAT, NLON), SURFACE_GEOPOTENTIAL))

    era5._load_model_level(no_axis_path)
    assert np.all(np.isfinite(era5._zs))


def test_unreadable_z_surface_raises(era5: ERA5, fetched: Path, tmp_path: Path) -> None:
    """A z_surface whose levels differ is not a surface field: raise, do not fall back."""
    bad_path = tmp_path / 'z_surface_two_levels.nc'
    with xr.open_dataset(fetched) as ds:
        base = ds['z_surface'].isel(sfc_level=0, drop=True).values  # (1, NLAT, NLON)
        two_lev = np.stack([base, base + 1.0], axis=1)             # (1, 2, NLAT, NLON)
        ds = ds.drop_vars('z_surface').assign_coords(two_model_level=[1, 2])
        ds['z_surface'] = (('valid_time', 'two_model_level', 'latitude', 'longitude'), two_lev)
        ds.to_netcdf(bad_path)

    with pytest.raises(ValueError, match='z_surface'):
        era5._makeDataCubes(bad_path)


def test_conflicting_partial_level_raises(era5: ERA5, fetched: Path, tmp_path: Path) -> None:
    """A level that is only partly finite is neither padding nor a surface field.

    The reader must not quietly read the one complete level of a variable
    whose other levels disagree with it: a surface field plus a second level
    that differs by 10 km but has a single NaN is a damaged file, not a
    padded one.
    """
    for name in ('z_surface', 'lnsp'):
        bad_path = tmp_path / f'{name}_conflicting_partial_level.nc'
        with xr.open_dataset(fetched) as ds:
            base = ds[name].isel(sfc_level=0, drop=True).values
            lvl1 = base + 10_000.0
            lvl1[..., 0, 0] = np.nan
            two_lev = np.stack([base, lvl1], axis=1)
            ds = ds.drop_vars(name).assign_coords(two_model_level=[1, 2])
            ds[name] = (('valid_time', 'two_model_level', 'latitude', 'longitude'), two_lev)
            ds.to_netcdf(bad_path)

        with pytest.raises(ValueError, match=name):
            era5._makeDataCubes(bad_path)


def test_inf_padding_raises(era5: ERA5, fetched: Path, tmp_path: Path) -> None:
    """Padding is NaN; levels filled with Inf are not recognized as padding."""
    bad_path = tmp_path / 'z_surface_inf_padding.nc'
    with xr.open_dataset(fetched) as ds:
        base = ds['z_surface'].isel(sfc_level=0, drop=True).values
        inf_lev = np.full_like(base, np.inf)
        two_lev = np.stack([base, inf_lev], axis=1)
        ds = ds.drop_vars('z_surface').assign_coords(two_model_level=[1, 2])
        ds['z_surface'] = (('valid_time', 'two_model_level', 'latitude', 'longitude'), two_lev)
        ds.to_netcdf(bad_path)

    with pytest.raises(ValueError, match='z_surface'):
        era5._makeDataCubes(bad_path)


def test_damaged_full_level_z_raises(era5: ERA5, fetched: Path, tmp_path: Path) -> None:
    """Without z_surface, a z cube that is neither a surface field nor whole is rejected.

    A cube whose top level is complete but whose other levels each miss a
    cell must not be read as a surface field from that top level (the
    integration would start ~80 km up), nor handed to the lowest-full-level
    fallback, whose level is not finite.
    """
    bad_path = tmp_path / 'damaged_full_level_z.nc'
    with xr.open_dataset(fetched) as ds:
        ds = ds.drop_vars('z_surface')
        z = ds['z'].values.copy()
        z[0, 1:, 0, 0] = np.nan
        ds['z'] = (ds['z'].dims, z)
        ds.to_netcdf(bad_path)

    with pytest.raises(ValueError, match='full model-level cube'):
        era5._makeDataCubes(bad_path)


def test_unreadable_lnsp_raises(era5: ERA5, fetched: Path, tmp_path: Path) -> None:
    """The lnsp field is held to the same contract as z_surface."""
    bad_path = tmp_path / 'lnsp_all_nan.nc'
    with xr.open_dataset(fetched) as ds:
        ds['lnsp'] = (ds['lnsp'].dims, np.full(ds['lnsp'].shape, np.nan))
        ds.to_netcdf(bad_path)

    with pytest.raises(ValueError, match='lnsp'):
        era5._makeDataCubes(bad_path)


def test_single_row_domain_keeps_surface_fields_2d(era5: ERA5, fetched: Path) -> None:
    """A query domain one grid row wide must not collapse the surface fields.

    The reader folds the time and level axes by name and keeps latitude and
    longitude even when one of them has length one. A plain ``squeeze`` would
    drop the latitude axis here and hand calcgeoh 1D surface fields.
    """
    era5._ll_bounds = (49.9, 50.1, 8.9, 10.1)  # only the 50.0 N row (set_latlon_bounds would pad this)

    *_, t, q, lnsp, z, z_surface = era5._makeDataCubes(fetched)

    assert lnsp.shape == (1, NLON)
    assert z_surface.shape == (1, NLON)
    assert np.array_equal(z_surface, np.full((1, NLON), SURFACE_GEOPOTENTIAL))


def test_column_heights_start_at_the_surface(era5: ERA5, fetched: Path) -> None:
    """The loader reproduces the heights the fetch step computed.

    The loader re-runs the hydrostatic integration from the surface
    geopotential; the fetch step already did the same integration from the
    same inputs when it built the stored z cube, so the reconstructed lowest
    full level must match the stored one to numerical precision. Starting the
    integration from the lowest full level instead (the pre-fix behavior)
    shifts every column up by that level's height above the terrain (~10 m
    here), which this tolerance rejects.
    """
    *_, z, _ = era5._makeDataCubes(fetched)
    era5._load_model_level(fetched)

    # stored cube runs top -> surface with descending latitude; _zs runs
    # surface -> top with ascending latitude
    expected_lowest = geo_to_ht(era5._lats, z[-1, ::-1] / _g0)
    # The match is exact (0 m on this fixture), so the tolerance only absorbs
    # rounding. That also makes this an end-to-end guard for #819: if the fetch
    # stored virtual temperature as t again, the loader would apply the moisture
    # factor twice and land ~6 mm above the stored level.
    assert np.allclose(era5._zs[..., 0], expected_lowest, atol=1e-6)


def test_legacy_file_without_z_surface_falls_back(
    era5: ERA5, fetched: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Files fetched by v0.6.0 before z_surface was stored still load, with the old offset and a warning."""
    legacy_path = tmp_path / 'legacy.nc'
    with xr.open_dataset(fetched) as ds:
        ds.drop_vars('z_surface').to_netcdf(legacy_path)

    *_, z, z_surface = era5._makeDataCubes(legacy_path)
    assert z_surface is None

    with caplog.at_level(logging.WARNING, logger='RAiDER'):
        era5._load_model_level(legacy_path)
    zs_legacy = era5._zs.copy()

    # The fallback is not silent: cached raws are reused by processWM, so the
    # user has to be told the file is stale and how to replace it.
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(str(legacy_path) in w and 'surface geopotential' in w and 'Delete the file' in w for w in warnings)
    era5._load_model_level(fetched)

    # The fallback starts the integration at the lowest full level, so every
    # column sits higher than the fixed one by exactly that level's height
    # above the terrain.
    lowest_level_agl = (z[-1, ::-1] - SURFACE_GEOPOTENTIAL) / _g0
    assert np.allclose(zs_legacy[..., 0] - era5._zs[..., 0], lowest_level_agl, atol=1e-2)


def _surface_only_variants(tmp_path: Path) -> dict[str, Path]:
    """The pre-v0.6.0 raw as tracked, and rewritten into the other surface-only layouts."""
    with xr.open_dataset(PRE_V060_RAW) as ds:
        ds = ds.load()
    level = ds['z'].dims[1]
    paths = {'padded_on_level_axis': PRE_V060_RAW}

    own_axis = ds.copy()
    for name in ('z', 'lnsp'):
        own_axis[name] = ds[name].isel({level: [0]}).rename({level: 'surface_level'})
    paths['own_size1_level_axis'] = tmp_path / 'own_axis.nc'
    own_axis.to_netcdf(paths['own_size1_level_axis'])

    no_axis = ds.copy()
    for name in ('z', 'lnsp'):
        no_axis[name] = ds[name].isel({level: 0}, drop=True)
    paths['no_level_axis'] = tmp_path / 'no_axis.nc'
    no_axis.to_netcdf(paths['no_level_axis'])
    return paths


def _model_for(path: Path) -> ERA5:
    """An ERA5 model whose bounds keep every point of the file."""
    model = ERA5()
    model.setLevelType('ml')
    with xr.open_dataset(path) as ds:
        lats = ds['latitude'].values
        lons = ((ds['longitude'].values + 180) % 360) - 180
    model._ll_bounds = (lats.min() - 0.01, lats.max() + 0.01, lons.min() - 0.01, lons.max() + 0.01)
    return model


def test_surface_only_z_layouts_load_identically(tmp_path: Path) -> None:
    """Every surface-only layout of z/lnsp yields the same finite heights.

    Files written by v0.5.x store the downloaded surface geopotential itself
    in z, on one level of the shared level axis; v0.6.0 up to this change read
    them as all-NaN heights without raising. HRES model-level files go through
    the same reader and very likely use one of these layouts.
    """
    paths = _surface_only_variants(tmp_path)
    loaded = {}
    for name, path in paths.items():
        model = _model_for(path)
        model._load_model_level(path)
        assert np.all(np.isfinite(model._zs)), name
        loaded[name] = model._zs

    reference = loaded.pop('padded_on_level_axis')
    for name, zs in loaded.items():
        assert np.array_equal(zs, reference), name


def test_pre_v060_file_starts_columns_at_the_terrain() -> None:
    """The lowest full level sits a few metres to tens of metres above the stored surface."""
    model = _model_for(PRE_V060_RAW)
    *_, z_surface = model._makeDataCubes(PRE_V060_RAW)
    model._load_model_level(PRE_V060_RAW)

    terrain = geo_to_ht(model._lats, z_surface[::-1] / _g0)  # file latitude is descending
    above = model._zs[..., 0] - terrain
    assert np.all((above > 5) & (above < 30))


def test_temperature_is_written_as_downloaded(era5: ERA5, fetched: Path) -> None:
    """_get_from_cds must store the downloaded t, not the virtual temperature calcgeoh uses (#819)."""
    _, _, _, _, t, *_ = era5._makeDataCubes(fetched)

    np.testing.assert_array_equal(t, _t())


def test_load_model_level_keeps_the_real_temperature(era5: ERA5, fetched: Path) -> None:
    """_load_model_level must not pick up calcgeoh's virtual temperature either (#819)."""
    era5._load_model_level(fetched)

    # (level, lat, lon) top-to-bottom -> (lat, lon, level) bottom-to-top
    np.testing.assert_array_equal(era5._t, np.flip(_t().transpose(1, 2, 0), axis=2))


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_correct_file_is_not_flagged_as_storing_virtual_temperature(
    era5: ERA5, fetched: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file fetched with the fix reproduces its stored lowest level exactly and loads without the warning."""
    with caplog.at_level(logging.WARNING, logger='RAiDER'):
        era5._load_model_level(fetched)

    assert not any('virtual temperature' in w for w in _warnings(caplog))


def test_file_storing_virtual_temperature_is_flagged(
    era5: ERA5, fetched: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A raw fetched before the #819 fix stores virtual temperature as t; it must not load silently."""
    stale_path = tmp_path / 'stale.nc'
    with xr.open_dataset(fetched) as ds:
        ds = ds.load()
    ds['t'] = ds['t'] * (1 + 0.609133 * ds['q'])
    ds.to_netcdf(stale_path)

    with caplog.at_level(logging.WARNING, logger='RAiDER'):
        era5._load_model_level(stale_path)

    assert any(
        str(stale_path) in w and 'virtual temperature' in w and 'Delete the file' in w for w in _warnings(caplog)
    )


def test_surface_only_layouts_are_not_flagged_as_storing_virtual_temperature(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Pre-v0.6.0 files store no full-level z to check against, and their t is the downloaded temperature."""
    paths = _surface_only_variants(tmp_path)
    with xr.open_dataset(PRE_V060_RAW) as ds:
        ds = ds.load()
    # The surface field repeated on every level, which the reader also accepts. Its
    # z has the full cube's shape and is finite, so only the comparison with the
    # surface field keeps it from being checked as if it stored a full level.
    repeated = ds.copy()
    repeated['z'] = (ds['z'].dims, np.broadcast_to(ds['z'].values[:, :1], ds['z'].shape).copy())
    assert np.isfinite(repeated['z'].values).all()
    paths['repeated_on_every_level'] = tmp_path / 'repeated.nc'
    repeated.to_netcdf(paths['repeated_on_every_level'])

    for name, path in paths.items():
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='RAiDER'):
            _model_for(path)._load_model_level(path)
        assert not any('virtual temperature' in w for w in _warnings(caplog)), name


def test_fallback_warning_also_flags_virtual_temperature(
    era5: ERA5, fetched: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Every file without z_surface came from a fetch that also stored virtual temperature as t (#819)."""
    legacy_path = tmp_path / 'legacy.nc'
    with xr.open_dataset(fetched) as ds:
        ds.drop_vars('z_surface').to_netcdf(legacy_path)

    with caplog.at_level(logging.WARNING, logger='RAiDER'):
        era5._load_model_level(legacy_path)

    assert any('surface geopotential' in w and 'virtual temperature' in w for w in _warnings(caplog))
