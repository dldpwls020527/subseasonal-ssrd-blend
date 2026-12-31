from datetime import date, timedelta

import numpy as np
import pytest
import xarray as xr

from ssrd_blend.align import deaccumulate, read_ecmwf_daily, read_era5_daily
from ssrd_blend.blend import fit_alpha
from ssrd_blend.climatology import doy0, fit_harmonic_climatology, harmonic_design
from ssrd_blend.grid import Grid
from ssrd_blend.model import predict, select_train


def test_deaccumulate():
    daily = np.array([[[10.0]], [[12.0]], [[8.0]]])
    acc = np.cumsum(daily, axis=0) * 1e6
    np.testing.assert_allclose(deaccumulate(acc), daily)


def test_read_files_crop_and_units(tmp_path):
    lat = np.arange(90, -90.1, -2.5)
    lon = np.arange(0, 360, 2.5)
    grid = Grid.from_spec((50, 15, 15), (100, 150, 21))
    field = np.add.outer(lat, lon / 100.0)
    acc = np.stack([field * (k + 1) * 1e6 for k in range(3)]).astype(np.float32)
    xr.Dataset({"ssrd": (("step", "latitude", "longitude"), acc)},
               coords={"step": [24.0, 48.0, 72.0], "latitude": lat, "longitude": lon}
               ).to_netcdf(tmp_path / "e.nc")
    out = read_ecmwf_daily(tmp_path / "e.nc", grid)
    want = np.add.outer(grid.lat, grid.lon / 100.0)
    assert out.shape == (3, 15, 21)
    np.testing.assert_allclose(out[2], want, rtol=1e-5)
    xr.Dataset({"ssrd": (("time", "latitude", "longitude"), (field / 24e-6)[None])},
               coords={"time": [0], "latitude": lat, "longitude": lon}).to_netcdf(tmp_path / "t.nc")
    np.testing.assert_allclose(read_era5_daily(tmp_path / "t.nc", grid, 24e-6), want, rtol=1e-10)


def _aligned_from_series(series, start, nlead=5, step=7):
    """Turn a (ndays, ny, nx) daily series into an aligned-like target array."""
    centers, tgt = [], []
    for s in range(0, len(series) - nlead, step):
        centers.append((start + timedelta(days=s)).isoformat())
        tgt.append(series[s:s + nlead])
    return np.stack(tgt), centers


def test_harmonic_climatology_recovers_cycle_and_is_causal():
    start = date(2018, 1, 1)
    days = [start + timedelta(days=i) for i in range(3 * 365)]
    coef = np.array([15.0, -7.0, 1.5, 0.4, -0.3, 0.1, 0.05])
    clean = harmonic_design([doy0(d) for d in days]) @ coef
    series = np.broadcast_to(clean[:, None, None], (len(days), 2, 3)).copy()
    # Year 2020 is corrupted: a cutoff of 2019 must not see it.
    series[[d.year == 2020 for d in days]] += 100.0
    tgt, centers = _aligned_from_series(series, start)
    clim = fit_harmonic_climatology(tgt, centers, 2019, verbose=False)
    np.testing.assert_allclose(clim[:, 0, 0], harmonic_design(np.arange(366)) @ coef, atol=1e-4)


def test_alpha_recovers_regression_slope_and_clips():
    rng = np.random.default_rng(0)
    n, nlead = 200, 3
    clim = np.zeros((366, 4, 4))
    centers = [(date(2018, 1, 1) + timedelta(days=7 * i)).isoformat() for i in range(n)]
    anom = rng.normal(size=(n, nlead, 4, 4))
    truth = anom.copy()
    fc = np.empty_like(anom)
    fc[:, 0] = anom[:, 0]                                    # perfect -> alpha 1
    fc[:, 1] = anom[:, 1] / 0.3                              # over-amplified -> alpha 0.3
    fc[:, 2] = -anom[:, 2]                                   # anti-correlated -> clipped to 0
    a = fit_alpha(fc, truth, centers, clim)
    np.testing.assert_allclose(a, [1.0, 0.3, 0.0], atol=1e-12)


def test_purge_drops_inits_reaching_test_year():
    centers = ["2018-11-30", "2018-12-03", "2018-12-10"]
    # 2019-01-01 minus 2018-12-03 = 29 days (kept), minus 2018-12-10 = 22 days (dropped)
    assert list(select_train(centers, {2018}, 2019, 28)) == [0, 1]


def test_predict_refuses_fitted_period(tmp_path):
    lat, lon = np.linspace(50, 15, 15), np.linspace(100, 150, 21)
    acc = np.cumsum(np.full((3, 15, 21), 10.0), axis=0) * 1e6
    xr.Dataset({"ssrd": (("step", "latitude", "longitude"), acc.astype(np.float32))},
               coords={"step": [24.0, 48.0, 72.0], "latitude": lat, "longitude": lon}
               ).to_netcdf(tmp_path / "e.nc")
    np.save(tmp_path / "clim.npy", np.full((366, 15, 21), 12.0, np.float32))
    model = {"alpha": [1.0, 0.5, 0.0], "nlead": 3, "train_years": [2018, 2019], "clim_cutoff": 2019,
             "climatology_file": str(tmp_path / "clim.npy"), "version": "test",
             "grid": {"lat": [50.0, 15.0, 15], "lon": [100.0, 150.0, 21]}}
    with pytest.raises(ValueError):
        predict(model, {"2019-06-03": tmp_path / "e.nc"})
    ds = predict(model, {"2020-06-01": tmp_path / "e.nc"})
    np.testing.assert_allclose(ds["ssrd_hybrid"].values[0, :, 0, 0], [10.0, 11.0, 12.0], rtol=1e-6)
