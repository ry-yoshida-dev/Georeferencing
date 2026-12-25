from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True)
class GtxGrid:
    """A geoid grid in the GTX format that PROJ reads, with heights linear in place."""

    south: float
    west: float
    step: float
    rows: int
    columns: int
    offset: float
    north_slope: float
    east_slope: float

    def height(self, latitude: Float64Array, longitude: Float64Array) -> Float64Array:
        return (
            self.offset
            + self.north_slope * (latitude - self.south)
            + self.east_slope * (longitude - self.west)
        )

    def write(self, path: Path) -> Path:
        latitude = self.south + self.step * np.arange(self.rows, dtype=np.float64)
        longitude = self.west + self.step * np.arange(self.columns, dtype=np.float64)
        grid = self.height(latitude[:, np.newaxis], longitude[np.newaxis, :])
        header = struct.pack(
            ">4d2i",
            self.south,
            self.west,
            self.step,
            self.step,
            self.rows,
            self.columns,
        )
        _ = path.write_bytes(header + grid.astype(">f4").tobytes())
        return path
