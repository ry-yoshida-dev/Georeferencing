from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import Float64Array
from geo_coordinate import GeoCoordinates, GeodeticCrs, Geoid

from ..geoid_undulation import GeoidUndulation


@dataclass(frozen=True, eq=False)
class GridGeoidUndulation(GeoidUndulation):
    """
    Geoid heights interpolated bilinearly from the grid of a geoid model.

    The grid is read by GeoCoordinate's `Geoid` from a local file, such as
    GSIGEO2011 or JPGEO2024 for Japan or EGM2008 worldwide, so no height is looked up
    over the network. The heights are on the datum of the model, JGD2011 for the
    Japanese models and WGS 84 for the global ones.

    Parameters
    ----------
    geoid : Geoid
        The grid of a geoid model.
    """

    geoid: Geoid
    geodetic_crs: GeodeticCrs = field(init=False)

    def __post_init__(self) -> None:
        """Take the datum of the model."""
        object.__setattr__(self, "geodetic_crs", self.geoid.model.geodetic_crs)

    @override
    def heights(self, coordinates: GeoCoordinates) -> Float64Array:
        """
        Return the geoid heights interpolated at places.

        Parameters
        ----------
        coordinates : GeoCoordinates
            Latitudes and longitudes on ``geodetic_crs``, N places.

        Returns
        -------
        Float64Array
            Geoid heights above the ellipsoid of ``geodetic_crs`` in meters, shape
            (N,).

        Raises
        ------
        ValueError
            If a place lies outside the grid.
        """
        # The altitude of a point on the ellipsoid is minus the geoid height there.
        altitude = self.geoid.to_altitude(coordinates, np.zeros(len(coordinates)))
        return -np.asarray(altitude.meter, dtype=np.float64)
