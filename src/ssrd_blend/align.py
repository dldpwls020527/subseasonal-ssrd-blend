"""Pair ECMWF subseasonal SSRD forecasts with ERA5 daily targets on a common grid.

ECMWF input
    One NetCDF file per initialisation containing ``ssrd`` accumulated from the start of the
    forecast (J m^-2) at steps 24, 48, ..., 24*nlead hours. Daily totals are obtained by
    differencing consecutive steps: ``daily[0] = acc[0]``, ``daily[k] = acc[k] - acc[k-1]``.
ERA5 input
    One NetCDF file per calendar day containing ``ssrd`` (any leading singleton dims). The
    multiplicative ``era5_scale`` converts the stored value to MJ m^-2 day^-1; for a daily
    mean of hourly accumulations in J m^-2 it is ``24e-6``.

Output (``.npz``)
    ``ecmwf``  (n_init, nlead, ny, nx) float32  ECMWF daily SSRD, MJ m^-2 day^-1
    ``target`` (n_init, nlead, ny, nx) float32  ERA5 daily SSRD on the same valid days
    ``centers`` (n_init,) ISO dates of lead 0 (``init - init_offset_days``)
    ``lat``, ``lon`` target grid
"""
from __future__ import annotations

import glob
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from .grid import Grid

ECMWF_GLOB = "{year}/{month}/{date}_*.nc"
ERA5_NAME = "{date}_daily.nc"


def _dim(da: xr.DataArray, *names: str) -> str:
    for n in names:
        if n in da.dims:
            return n
    raise KeyError(f"none of {names} in dims {da.dims}")


def _coord(ds: xr.Dataset, *names: str) -> np.ndarray:
    for n in names:
        if n in ds.coords or n in ds.variables:
            return ds[n].values
    raise KeyError(f"none of {names} in dataset")


def deaccumulate(acc: np.ndarray) -> np.ndarray:
    """Accumulated J m^-2 at 24 h steps -> daily totals in MJ m^-2 day^-1."""
    daily = np.empty_like(acc)
    daily[0] = acc[0]
    daily[1:] = acc[1:] - acc[:-1]
    return daily / 1e6


def read_ecmwf_daily(path: str | Path, grid: Grid, var: str = "ssrd") -> np.ndarray:
    """ECMWF file -> daily SSRD (nlead, ny, nx) in MJ m^-2 day^-1 on ``grid``.

    Only the target rows/columns are read from disk.
    """
    with xr.open_dataset(path) as ds:
        da = ds[var]
        latd, lond = _dim(da, "latitude", "lat"), _dim(da, "longitude", "lon")
        ri, ci = grid.indices(da[latd].values, da[lond].values)
        acc = da.isel({latd: xr.DataArray(ri, dims="y"), lond: xr.DataArray(ci, dims="x")}).values
    return deaccumulate(acc)


def read_era5_daily(path: str | Path, grid: Grid, scale: float, var: str = "ssrd") -> np.ndarray:
    """ERA5 daily file -> (ny, nx) float64 in MJ m^-2 day^-1 on ``grid``."""
    with xr.open_dataset(path) as ds:
        name = var if var in ds else list(ds.data_vars)[0]
        v = ds[name].values
        while v.ndim > 2:
            v = v[0]
        lat = _coord(ds, "latitude", "lat")
        lon = _coord(ds, "longitude", "lon")
        ri, ci = grid.indices(lat, lon)
        out = v[ri][:, ci].astype(np.float64)
    return out * scale


def find_inits(ecmwf_dir: str | Path, years: tuple[int, int], subsample_every: int = 1) -> list[str]:
    """Sorted initialisation dates (ISO) found under ``ecmwf_dir/YYYY/MM/``.

    ``subsample_every=2`` keeps every second initialisation.
    """
    inits = set()
    for f in glob.glob(str(Path(ecmwf_dir) / "*" / "*" / "*.nc")):
        d = Path(f).stem.split("_")[0]
        try:
            if years[0] <= int(d[:4]) <= years[1]:
                date.fromisoformat(d)
                inits.add(d)
        except ValueError:
            continue
    return sorted(inits)[::subsample_every]


def ecmwf_path(ecmwf_dir: str | Path, init_iso: str) -> Path | None:
    fs = glob.glob(str(Path(ecmwf_dir) / ECMWF_GLOB.format(
        year=init_iso[:4], month=init_iso[5:7], date=init_iso)))
    return Path(sorted(fs)[0]) if fs else None


def build_aligned(ecmwf_dir: str | Path, era5_dir: str | Path, grid: Grid, *,
                  years: tuple[int, int], era5_scale: float = 24e-6, init_offset_days: int = 0,
                  subsample_every: int = 2, nlead: int = 28, inits: list[str] | None = None,
                  out: str | Path | None = None, verbose: bool = True) -> dict:
    """Build the aligned forecast/target arrays.

    Initialisations with a missing file, or with any non-finite value in either the forecast
    or the target stack, are skipped (no gap filling).
    """
    if inits is None:
        inits = find_inits(ecmwf_dir, years, subsample_every)
    era5_cache: dict[str, np.ndarray | None] = {}

    def era5(vd: str):
        if vd not in era5_cache:
            f = Path(era5_dir) / ERA5_NAME.format(date=vd)
            era5_cache[vd] = read_era5_daily(f, grid, 1.0) if f.exists() else None
        return era5_cache[vd]

    Es, Ts, Cs = [], [], []
    for n, init in enumerate(inits):
        f = ecmwf_path(ecmwf_dir, init)
        if f is None:
            continue
        ed = read_ecmwf_daily(f, grid)
        if ed.shape[0] < nlead or not np.isfinite(ed[:nlead]).all():
            continue
        center = (date.fromisoformat(init) - timedelta(days=init_offset_days)).isoformat()
        ts = np.empty((nlead,) + grid.shape)
        for k in range(nlead):
            e = era5((date.fromisoformat(center) + timedelta(days=k)).isoformat())
            ts[k] = np.nan if e is None else e
        ts = ts * era5_scale
        if not np.isfinite(ts).all():
            continue
        Es.append(ed[:nlead].astype(np.float32))
        Ts.append(ts.astype(np.float32))
        Cs.append(center)
        if verbose and (n + 1) % 100 == 0:
            print(f"[align] {n + 1}/{len(inits)} (kept {len(Cs)})", flush=True)
    if not Cs:
        raise RuntimeError("no initialisation had a complete forecast and target")
    res = {"ecmwf": np.stack(Es), "target": np.stack(Ts), "centers": np.array(Cs),
           "lat": grid.lat, "lon": grid.lon}
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **res)
        if verbose:
            print(f"[align] wrote {out}: {len(Cs)} inits {Cs[0]}..{Cs[-1]}", flush=True)
    return res


def load_aligned(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}
