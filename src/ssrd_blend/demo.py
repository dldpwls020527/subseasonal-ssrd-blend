"""End-to-end demonstration on small synthetic files (no external data needed).

The synthetic truth is a seasonal cycle plus a persistent (AR(1)) anomaly. The synthetic
"ECMWF" forecast is biased and its anomaly correlation decays with lead, so the fitted
weights should fall with lead.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

GRID = {"lat": [50.0, 15.0, 15], "lon": [100.0, 150.0, 21]}
YEARS = (2018, 2020)
NLEAD = 28


def _truth(rng, lat, lon, days):
    doy = np.array([d.timetuple().tm_yday for d in days], np.float64)
    amp = 6.0 + 0.1 * (lat - 15.0)                                    # stronger cycle further north
    clim = 14.0 + amp[None, :, None] * np.cos(2 * np.pi * (doy - 172) / 365.25)[:, None, None]
    clim = np.broadcast_to(clim, (len(days), len(lat), len(lon))).copy()
    anom = np.zeros_like(clim)
    for t in range(1, len(days)):
        anom[t] = 0.85 * anom[t - 1] + rng.normal(0, 2.0, size=(len(lat), len(lon))) * 0.4 \
            + rng.normal(0, 2.0) * 0.6
    return np.clip(clim + anom, 0.5, None), clim


def write_synthetic(root: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    lat = np.linspace(*GRID["lat"][:2], GRID["lat"][2])
    lon = np.linspace(*GRID["lon"][:2], GRID["lon"][2])
    d0, d1 = date(YEARS[0], 1, 1), date(YEARS[1], 12, 31) + timedelta(days=NLEAD)
    days = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    truth, clim = _truth(rng, lat, lon, days)
    era = root / "era5_daily"
    era.mkdir(parents=True, exist_ok=True)
    for t, d in enumerate(days):                                       # ERA5-like: daily mean of hourly J m-2
        xr.Dataset({"ssrd": (("time", "latitude", "longitude"), (truth[t] / 24e-6)[None].astype(np.float32))},
                   coords={"time": [np.datetime64(d)], "latitude": lat, "longitude": lon}
                   ).to_netcdf(era / f"{d.isoformat()}_daily.nc")
    ecm = root / "ecmwf"
    inits = [d for d in days if d.year <= YEARS[1] and d.weekday() in (0, 3)]   # twice weekly
    rho = 0.97 ** np.arange(NLEAD) * np.exp(-np.arange(NLEAD) / 6.0)
    for d in inits:
        t0 = days.index(d)
        a = truth[t0:t0 + NLEAD] - clim[t0:t0 + NLEAD]
        noise = rng.normal(0, a.std() + 1e-6, size=a.shape)
        fc = clim[t0:t0 + NLEAD] + 0.8 + rho[:, None, None] * a + np.sqrt(1 - rho ** 2)[:, None, None] * noise
        acc = np.cumsum(np.clip(fc, 0, None), axis=0) * 1e6              # accumulated J m-2
        out = ecm / f"{d.year}" / f"{d.month:02d}"
        out.mkdir(parents=True, exist_ok=True)
        xr.Dataset({"ssrd": (("step", "latitude", "longitude"), acc.astype(np.float32))},
                   coords={"step": 24.0 * np.arange(1, NLEAD + 1), "latitude": lat, "longitude": lon}
                   ).to_netcdf(out / f"{d.isoformat()}_00.nc")


def run_demo(out: str | Path = "demo_run") -> None:
    from .cli import main as cli

    root = Path(out).resolve()
    print(f"[demo] writing synthetic ECMWF/ERA5 files to {root}")
    write_synthetic(root)
    cfg = {"grid": GRID,
           "paths": {"ecmwf_dir": "ecmwf", "era5_dir": "era5_daily", "work_dir": "work",
                     "aligned": "work/aligned.npz"},
           "align": {"years": list(YEARS), "era5_scale": 24e-6, "subsample_every": 2, "nlead": NLEAD}}
    (root / "config.yaml").write_text(json.dumps(cfg, indent=1))      # JSON is valid YAML
    c = str(root / "config.yaml")
    cli(["align", "-c", c])
    cli(["fit", "-c", c, "--train-years", "2018", "2019", "--clim-cutoff", "2019",
         "-o", str(root / "work/model.json")])
    cli(["predict", "-m", str(root / "work/model.json"), "--ecmwf-dir", str(root / "ecmwf"),
         "--init", "2020-07-02", "-o", str(root / "work/forecast_2020-07-02.nc")])
    print("[demo] done")
