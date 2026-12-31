"""Fit the blend on training years, save it, and produce hybrid forecasts for new initialisations."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from . import __version__
from .align import read_ecmwf_daily
from .blend import clim_stack, fit_alpha, hybrid
from .climatology import climatology_path, load_or_fit
from .grid import Grid


def select_train(centers, train_years, before_year: int | None = None, purge_days: int = 28) -> np.ndarray:
    """Indices of training initialisations.

    With ``before_year`` set, initialisations whose 28-day window reaches into that year
    (lead 0 within ``purge_days`` of 1 January) are dropped, so training targets never overlap it.
    """
    out = []
    for i, c in enumerate(centers):
        d = date.fromisoformat(str(c))
        if d.year not in train_years:
            continue
        if before_year is not None and (date(before_year, 1, 1) - d).days <= purge_days:
            continue
        out.append(i)
    return np.array(out, dtype=int)


def fit_model(aligned: dict, train_years, clim_cutoff: int, work_dir: str | Path, *,
              grid_spec: dict, n_harmonics: int = 3, purge_before: int | None = None,
              purge_days: int = 28) -> dict:
    if clim_cutoff > max(train_years):
        raise ValueError("climatology cutoff must not be later than the last training year")
    centers = [str(c) for c in aligned["centers"]]
    tr = select_train(centers, set(train_years), purge_before, purge_days)
    if len(tr) < 10:
        raise ValueError(f"only {len(tr)} training initialisations")
    clim = load_or_fit(aligned, clim_cutoff, work_dir, n_harmonics)
    alpha = fit_alpha(aligned["ecmwf"][tr].astype(np.float64), aligned["target"][tr].astype(np.float64),
                      [centers[i] for i in tr], clim)
    return {"version": __version__, "method": "lead-adaptive ECMWF/climatology blend",
            "alpha": [float(a) for a in alpha], "nlead": int(len(alpha)),
            "train_years": sorted(int(y) for y in train_years), "n_train_inits": int(len(tr)),
            "train_period": [centers[tr[0]], centers[tr[-1]]],
            "clim_cutoff": int(clim_cutoff), "n_harmonics": int(n_harmonics),
            "climatology_file": str(climatology_path(work_dir, clim_cutoff, n_harmonics)),
            "grid": grid_spec, "units": "MJ m-2 day-1"}


def save_model(model: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(model, indent=1))


def load_model(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def forecast_dataset(inits, ecmwf: np.ndarray, clim: np.ndarray, alpha, centers,
                     grid: Grid, attrs: dict | None = None) -> xr.Dataset:
    """Hybrid, ECMWF and climatology fields for a set of initialisations as one Dataset."""
    n, nlead = ecmwf.shape[:2]
    clim_f = np.stack([clim_stack(clim, centers, k) for k in range(nlead)], axis=1)
    hyb = np.stack([hybrid(ecmwf[:, k], clim_f[:, k], alpha[k]) for k in range(nlead)], axis=1)
    valid = np.array([[np.datetime64(date.fromisoformat(str(c)) + timedelta(days=k)) for k in range(nlead)]
                      for c in centers])
    dims = ("init", "lead", "latitude", "longitude")
    ds = xr.Dataset(
        {"ssrd_hybrid": (dims, hyb.astype(np.float32)),
         "ssrd_ecmwf": (dims, ecmwf.astype(np.float32)),
         "ssrd_climatology": (dims, clim_f.astype(np.float32)),
         "alpha": (("lead",), np.asarray(alpha, np.float32))},
        coords={"init": np.array([np.datetime64(str(d)) for d in inits]), "lead": np.arange(nlead),
                "latitude": grid.lat, "longitude": grid.lon, "valid_date": (("init", "lead"), valid)})
    for v in ("ssrd_hybrid", "ssrd_ecmwf", "ssrd_climatology"):
        ds[v].attrs["units"] = "MJ m-2 day-1"
    ds["lead"].attrs["long_name"] = "lead day (0 = first 24 h after initialisation)"
    ds.attrs.update(attrs or {})
    return ds


def predict(model: dict, ecmwf_files: dict[str, str | Path], *, init_offset_days: int = 0,
            allow_in_sample: bool = False) -> xr.Dataset:
    """Hybrid forecasts for ``{init_iso: ecmwf_file}``.

    Initialisations in or before the last training / climatology year are refused unless
    ``allow_in_sample`` is set, so that reported scores cannot silently use fitted years.
    """
    last = max(max(model["train_years"]), model["clim_cutoff"])
    grid = Grid.from_spec(**model["grid"])
    clim = np.load(model["climatology_file"]).astype(np.float64)
    alpha = np.asarray(model["alpha"])
    inits, fields, centers = [], [], []
    for init in sorted(ecmwf_files):
        if int(init[:4]) <= last and not allow_in_sample:
            raise ValueError(f"init {init} is within the fitted period (<= {last}); "
                             "use allow_in_sample=True only for diagnostics")
        ed = read_ecmwf_daily(ecmwf_files[init], grid)[:model["nlead"]].astype(np.float64)
        inits.append(init)
        fields.append(ed)
        centers.append((date.fromisoformat(init) - timedelta(days=init_offset_days)).isoformat())
    return forecast_dataset(inits, np.stack(fields), clim, alpha, centers, grid,
                            {"title": "Lead-adaptive blended SSRD forecast",
                             "train_years": str(model["train_years"]),
                             "clim_cutoff": model["clim_cutoff"], "ssrd_blend_version": model["version"]})
