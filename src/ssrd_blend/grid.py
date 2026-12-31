"""Target grid definition and nearest-neighbour cropping."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(eq=False)
class Grid:
    """Regular latitude/longitude target grid (latitude may run north -> south)."""

    lat: np.ndarray
    lon: np.ndarray
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_spec(cls, lat=(50.0, 15.0, 141), lon=(100.0, 150.0, 201)) -> "Grid":
        """Build from ``(start, stop, n)`` triples, as in ``numpy.linspace``.

        The default is an East Asia domain (0.25 deg, 141 x 201).
        """
        return cls(np.linspace(float(lat[0]), float(lat[1]), int(lat[2])),
                   np.linspace(float(lon[0]), float(lon[1]), int(lon[2])))

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.lat), len(self.lon))

    def indices(self, src_lat: np.ndarray, src_lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row/column indices of the nearest source points (cached per source shape)."""
        key = (len(src_lat), float(src_lat[0]), len(src_lon), float(src_lon[0]))
        if key not in self._cache:
            self._cache[key] = (nearest_index(src_lat, self.lat), nearest_index(src_lon, self.lon))
        return self._cache[key]

    def box(self, lat: float, lon: float, half_width: float) -> tuple[np.ndarray, np.ndarray]:
        """Row/column indices of grid points within ``half_width`` degrees of a centre point."""
        return (np.where(np.abs(self.lat - lat) <= half_width)[0],
                np.where(np.abs(self.lon - lon) <= half_width)[0])


def nearest_index(src, targets) -> np.ndarray:
    """Index of the nearest value in ``src`` for each value in ``targets``."""
    src = np.asarray(src, dtype=np.float64)
    return np.array([int(np.argmin(np.abs(src - v))) for v in targets])
