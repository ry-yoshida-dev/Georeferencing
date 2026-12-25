from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from geo_coordinate import GeoCoordinates, GeodeticCrs

from ..geoid_undulation import GeoidUndulation


@dataclass(frozen=True)
class ConstantGeoidUndulation(GeoidUndulation):
    """
    One geoid height for every place.

    Over a site of a few kilometers the geoid height varies by centimeters, so a
    single value read from a geoid model or a benchmark at the site is a common
    substitute when the grid of the model is not at hand.

    Parameters
    ----------
    height : float
        Geoid height above the ellipsoid of ``geodetic_crs`` in meters.
    geodetic_crs : GeodeticCrs
        Datum of the model or benchmark the height was read from, such as JGD2011
        for GSIGEO2011 and JPGEO2024 or WGS 84 for EGM2008.

    Raises
    ------
    ValueError
        If ``height`` is not finite.
    """

    height: float
    geodetic_crs: GeodeticCrs

    def __post_init__(self) -> None:
        """Validate the height."""
        if not np.isfinite(self.height):
            raise ValueError(f"height must be finite, got {self.height}")

    @override
    def heights(self, coordinates: GeoCoordinates) -> Float64Array:
        """
        Return the constant geoid height at every place.

        Parameters
        ----------
        coordinates : GeoCoordinates
            Latitudes and longitudes on ``geodetic_crs``, N places.

        Returns
        -------
        Float64Array
            ``height`` repeated, shape (N,).
        """
        return np.full(len(coordinates), self.height)
