from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array
from geo_coordinate import GeoCoordinates, GeodeticCrs


class GeoidUndulation(ABC):
    """
    Height of the geoid above the ellipsoid of a datum at given places.

    An orthometric height plus this height is the ellipsoidal height of the same
    point on the ellipsoid of ``geodetic_crs``; the same geoid lies tens of meters
    higher or lower above the ellipsoid of another datum, so the datum is part of
    every geoid height.

    Attributes
    ----------
    geodetic_crs : GeodeticCrs
        Datum whose latitudes and longitudes place the heights, and whose ellipsoid
        the heights are measured from.
    """

    geodetic_crs: GeodeticCrs

    @abstractmethod
    def heights(self, coordinates: GeoCoordinates) -> Float64Array:
        """
        Return the geoid heights at places.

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
            If a place lies outside the model.
        """
