from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array


class GeoidUndulation(ABC):
    """
    Height of the geoid above the ellipsoid at given places.

    An orthometric height plus this height is the ellipsoidal height of the same
    point.
    """

    @abstractmethod
    def heights(self, latitude: Float64Array, longitude: Float64Array) -> Float64Array:
        """
        Return the geoid heights at places.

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
            If the arrays are misshapen or a place lies outside the model.
        """
