"""Lead-adaptive blend of the ECMWF forecast and the climatology.

For lead day k the hybrid forecast is

    hybrid_k = alpha_k * ECMWF_k + (1 - alpha_k) * clim(doy)

and alpha_k is the least-squares regression slope of the observed anomaly on the forecast
anomaly, pooled over all training initialisations and pixels, clipped to [0, 1]:

    alpha_k = clip( sum[(E - C)(T - C)] / sum[(E - C)^2], 0, 1 )

alpha_k near 1 keeps ECMWF (short leads); alpha_k near 0 falls back to climatology (long leads).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .climatology import doy0


def clim_at(clim: np.ndarray, center: str, lead: int) -> np.ndarray:
    """Climatology field for the valid date ``center + lead`` days."""
    return clim[doy0(date.fromisoformat(str(center)) + timedelta(days=lead))]


def clim_stack(clim: np.ndarray, centers, lead: int) -> np.ndarray:
    return np.stack([clim_at(clim, c, lead) for c in centers])


def fit_alpha(ecmwf: np.ndarray, target: np.ndarray, centers, clim: np.ndarray,
              leads=None) -> np.ndarray:
    """Per-lead blending weights from training data only.

    ``ecmwf``/``target`` are (n_init, nlead, ny, nx) arrays restricted to training inits.
    """
    nlead = ecmwf.shape[1]
    leads = range(nlead) if leads is None else leads
    alpha = np.zeros(nlead)
    for k in leads:
        c = clim_stack(clim, centers, k)
        u = ecmwf[:, k] - c
        v = target[:, k] - c
        den = (u * u).sum()
        alpha[k] = np.clip((u * v).sum() / den if den > 0 else 1.0, 0, 1)
    return alpha


def hybrid(ecmwf_k: np.ndarray, clim_k: np.ndarray, alpha_k: float) -> np.ndarray:
    return alpha_k * ecmwf_k + (1 - alpha_k) * clim_k


def hybrid_forecast(ecmwf: np.ndarray, center: str, clim: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Hybrid forecast (nlead, ny, nx) for one initialisation."""
    return np.stack([hybrid(ecmwf[k], clim_at(clim, center, k), alpha[k])
                     for k in range(ecmwf.shape[0])])
