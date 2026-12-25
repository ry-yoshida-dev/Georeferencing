from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from geo_coordinate import GeoCoordinates, GeodeticPosition


@dataclass(frozen=True)
class GeodeticSamples:
    """Random geodetic positions around a place, for exactness tests."""

    latitude: Float64Array
    longitude: Float64Array
    height: Float64Array

    @classmethod
    def around(
        cls,
        latitude: float,
        longitude: float,
        count: int,
        spread_degree: float,
        height_range: tuple[float, float],
        seed: int = 0,
    ) -> GeodeticSamples:
        generator = np.random.default_rng(seed)
        return cls(
            latitude=np.clip(
                latitude + generator.uniform(-spread_degree, spread_degree, count),
                -90.0,
                90.0,
            ),
            longitude=(
                longitude
                + generator.uniform(-spread_degree, spread_degree, count)
                + 180.0
            )
            % 360.0
            - 180.0,
            height=generator.uniform(*height_range, count),
        )

    @property
    def position(self) -> GeodeticPosition:
        return GeodeticPosition(
            coordinates=GeoCoordinates.from_degrees(
                latitude=self.latitude, longitude=self.longitude
            ),
            ellipsoidal_height=self.height,
        )
