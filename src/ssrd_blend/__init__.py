"""Lead-adaptive blending of ECMWF subseasonal SSRD forecasts with a causal harmonic climatology.

Pipeline
--------
1. :mod:`ssrd_blend.align`        ECMWF accumulated SSRD -> daily totals, paired with ERA5 daily targets.
2. :mod:`ssrd_blend.climatology`  Per-pixel annual-harmonic climatology fitted on years <= a cutoff only.
3. :mod:`ssrd_blend.blend`        Per-lead weight alpha_k fitted on training years; hybrid forecast.
4. :mod:`ssrd_blend.model`        Fit, save and apply the blend to new ECMWF initialisations.

All irradiance values are daily totals in MJ m^-2 day^-1.
"""

__version__ = "1.0.0"
