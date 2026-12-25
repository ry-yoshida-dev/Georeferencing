from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from geo_coordinate import Geoid

from ..geoid_undulation import GeoidUndulation


@dataclass(frozen=True, eq=False)
class GridGeoidUndulation(GeoidUndulation):
    """
    Geoid heights interpolated bilinearly from the grid of a geoid model.

    The grid is read by GeoCoordinate's `Geoid` from a local file, such as
    GSIGEO2011 or JPGEO2024 for Japan or EGM2008 worldwide, so no height is looked up
    over the network. Places are taken as given, although the grid is laid out on the
    datum of its model; a datum difference of a meter moves the geoid height by well
    under a millimeter.

    Parameters
    ----------
    geoid : Geoid
        The grid of a geoid model.
    """

    geoid: Geoid

    @override
    def heights(self, latitude: Float64Array, longitude: Float64Array) -> Float64Array:
        """
        Return the geoid heights interpolated at places.

        Parameters
        ----------
        latitude : Float64Array
            Geodetic latitudes in degrees, shape (N,).
        longitude : Float64Array
            Longitudes in degrees, shape (N,).

        Returns
        -------
        Float64Array
            Geoid heights above the ellipsoid in meters, shape (N,).

        Raises
        ------
        ValueError
            If the arrays are not 1D of the same shape or a place lies outside the
            grid.
        """
        heights = self.geoid.interpolate_heights(longitude, latitude)
        if np.any(np.isnan(heights)):
            raise ValueError(
                f"some places lie outside the grid of {self.geoid.model.label}"
            )
        return heights
