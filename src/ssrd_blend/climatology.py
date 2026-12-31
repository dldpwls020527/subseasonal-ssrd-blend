"""Causal per-pixel annual-harmonic SSRD climatology.

For a cutoff year Y the climatology is fitted only on target days whose *valid* date falls in a
year <= Y, so a test year never contributes to its own baseline. Each pixel is fitted by least
squares to an annual Fourier series with ``n_harmonics`` harmonics
(``1 + 2*n_harmonics`` coefficients).
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np

N_DOY = 366


def doy0(d: date) -> int:
    """Zero-based day of year (0..365)."""
    return d.timetuple().tm_yday - 1


def harmonic_design(doys, n_harmonics: int = 3) -> np.ndarray:
    """Design matrix ``[1, cos(2*pi*h*d/365.25), sin(...)]`` for h = 1..n_harmonics."""
    d = np.asarray(doys, np.float64)
    cols = [np.ones_like(d)]
    for h in range(1, n_harmonics + 1):
        cols.append(np.cos(2 * np.pi * h * d / 365.25))
        cols.append(np.sin(2 * np.pi * h * d / 365.25))
    return np.column_stack(cols)


def unique_valid_dates(centers, nlead: int) -> dict[date, tuple[int, int]]:
    """First ``(init_index, lead)`` that covers each valid date (overlapping forecasts deduplicated)."""
    rep: dict[date, tuple[int, int]] = {}
    for i, c in enumerate(centers):
        d0 = date.fromisoformat(str(c))
        for k in range(nlead):
            vd = d0 + timedelta(days=k)
            if vd not in rep:
                rep[vd] = (i, k)
    return rep


def fit_harmonic_climatology(target: np.ndarray, centers, cutoff_year: int,
                             n_harmonics: int = 3, ridge: float = 1e-6,
                             verbose: bool = True) -> np.ndarray:
    """Fit the climatology on valid dates with ``year <= cutoff_year``.

    Parameters
    ----------
    target : (n_init, nlead, ny, nx) daily truth (ERA5) in MJ m^-2 day^-1
    centers : ISO dates of lead 0 for each initialisation

    Returns
    -------
    (366, ny, nx) float32 climatology indexed by zero-based day of year.
    """
    _, nlead, ny, nx = target.shape
    rep = unique_valid_dates(centers, nlead)
    items = [(vd, ik) for vd, ik in rep.items() if vd.year <= cutoff_year]
    items.sort(key=lambda t: t[0].year)           # stable: keeps first-seen order within a year
    if not items:
        raise ValueError(f"no target days on or before {cutoff_year}")
    p = 2 * n_harmonics + 1
    xtx = np.zeros((p, p))
    xty = np.zeros((p, ny * nx))
    for vd, (i, k) in items:
        x = harmonic_design([doy0(vd)], n_harmonics)[0]
        f = np.asarray(target[i, k], np.float64).ravel()
        xtx += np.outer(x, x)
        xty += x[:, None] * f[None, :]
    coefs = np.linalg.solve(xtx + ridge * np.eye(p), xty)
    clim = (harmonic_design(np.arange(N_DOY), n_harmonics) @ coefs).reshape(N_DOY, ny, nx)
    if verbose:
        print(f"[climatology] cutoff {cutoff_year}: {len(items)} days "
              f"({items[0][0]}..{max(v for v, _ in items)}), mean {clim.mean():.3f} MJ", flush=True)
    return clim.astype(np.float32)


def climatology_path(work_dir: str | Path, cutoff_year: int, n_harmonics: int = 3) -> Path:
    return Path(work_dir) / f"clim_harmonic{n_harmonics}_{cutoff_year}.npy"


def load_or_fit(aligned: dict, cutoff_year: int, work_dir: str | Path,
                n_harmonics: int = 3, rebuild: bool = False) -> np.ndarray:
    """Cached climatology for ``cutoff_year`` as float64."""
    path = climatology_path(work_dir, cutoff_year, n_harmonics)
    if rebuild or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, fit_harmonic_climatology(aligned["target"], aligned["centers"],
                                               cutoff_year, n_harmonics))
    return np.load(path).astype(np.float64)
