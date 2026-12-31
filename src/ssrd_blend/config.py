"""YAML configuration loading. Relative paths are resolved against the config file's folder."""
from __future__ import annotations

from pathlib import Path

import yaml

from .grid import Grid

DEFAULTS = {
    "grid": {"lat": [50.0, 15.0, 141], "lon": [100.0, 150.0, 201]},
    "paths": {"work_dir": "work", "aligned": "work/aligned.npz"},
    "align": {"years": [2016, 2025], "era5_scale": 24e-6, "init_offset_days": 0,
              "subsample_every": 2, "nlead": 28},
    "climatology": {"n_harmonics": 3},
}
PATH_KEYS = {("paths", "ecmwf_dir"), ("paths", "era5_dir"), ("paths", "work_dir"), ("paths", "aligned")}


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    user = yaml.safe_load(path.read_text()) or {}
    cfg = {sec: {**vals, **(user.get(sec) or {})} for sec, vals in DEFAULTS.items()}
    for sec, key in PATH_KEYS:
        v = cfg[sec].get(key)
        if v:
            p = Path(v).expanduser()
            cfg[sec][key] = str(p if p.is_absolute() else (path.parent / p).resolve())
    return cfg


def grid_of(cfg: dict) -> Grid:
    return Grid.from_spec(**cfg["grid"])
