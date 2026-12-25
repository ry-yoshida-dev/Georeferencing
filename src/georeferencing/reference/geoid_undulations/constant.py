from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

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
        Geoid height above the ellipsoid in meters.

    Raises
    ------
    ValueError
        If ``height`` is not finite.
    """

    height: float

    def __post_init__(self) -> None:
        """Validate the height."""
        if not np.isfinite(self.height):
            raise ValueError(f"height must be finite, got {self.height}")

    @override
    def heights(self, latitude: Float64Array, longitude: Float64Array) -> Float64Array:
        """
        Return the constant geoid height at every place.

        Parameters
        ----------
        latitude : Float64Array
            Geodetic latitudes in degrees, shape (N,).
        longitude : Float64Array
            Longitudes in degrees, shape (N,).

        Returns
        -------
        Float64Array
            ``height`` repeated, shape (N,).

        Raises
        ------
        ValueError
            If the arrays are not 1D of the same shape.
        """
        if latitude.ndim != 1 or latitude.shape != longitude.shape:
            raise ValueError(
                "latitude and longitude must be 1D arrays of the same shape, "
                + f"got {latitude.shape} and {longitude.shape}"
            )
        return np.full(latitude.shape, self.height)
