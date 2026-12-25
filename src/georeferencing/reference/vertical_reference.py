from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import Float64Array

from .geoid_undulation import GeoidUndulation
from .height_reference import HeightReference


@dataclass(frozen=True, eq=False)
class VerticalReference:
    """
    What a height means, and how it relates to the ellipsoid.

    Heights are never guessed: an orthometric height comes with the geoid model that
    turns it into an ellipsoidal height, and an ellipsoidal height comes without one.

    Parameters
    ----------
    height_reference : HeightReference
        Surface the heights are measured from.
    geoid : GeoidUndulation | None, default None
        Geoid heights for orthometric heights; ``None`` for ellipsoidal heights.

    Raises
    ------
    ValueError
        If orthometric heights lack a geoid, or ellipsoidal heights have one.
    """

    height_reference: HeightReference
    geoid: GeoidUndulation | None = None

    def __post_init__(self) -> None:
        """Validate that a geoid is given exactly when it is needed."""
        if self.height_reference.is_geoid_required and self.geoid is None:
            raise ValueError("orthometric heights need a geoid")
        if not self.height_reference.is_geoid_required and self.geoid is not None:
            raise ValueError("ellipsoidal heights take no geoid")

    @classmethod
    def ellipsoidal(cls) -> VerticalReference:
        """
        Return the reference of heights above the ellipsoid.

        Returns
        -------
        VerticalReference
            Ellipsoidal heights.
        """
        return cls(HeightReference.ELLIPSOIDAL)

    @classmethod
    def orthometric(cls, geoid: GeoidUndulation) -> VerticalReference:
        """
        Return the reference of heights above a geoid.

        Parameters
        ----------
        geoid : GeoidUndulation
            Geoid heights above the ellipsoid.

        Returns
        -------
        VerticalReference
            Orthometric heights.
        """
        return cls(HeightReference.ORTHOMETRIC, geoid)

    def to_ellipsoidal(
        self, latitude: npt.ArrayLike, longitude: npt.ArrayLike, heights: npt.ArrayLike
    ) -> Float64Array:
        """
        Convert heights of this reference to ellipsoidal heights.

        Parameters
        ----------
        latitude : array_like
            Geodetic latitudes in degrees, shape (N,).
        longitude : array_like
            Longitudes in degrees, shape (N,).
        heights : array_like
            Heights in meters, shape (N,).

        Returns
        -------
        Float64Array
            Ellipsoidal heights in meters, shape (N,).

        Raises
        ------
        ValueError
            If the arrays are not 1D of one shape or a place lies outside the geoid.
        """
        values = self._heights(latitude, longitude, heights)
        return values + self._geoid_heights(latitude, longitude)

    def from_ellipsoidal(
        self, latitude: npt.ArrayLike, longitude: npt.ArrayLike, heights: npt.ArrayLike
    ) -> Float64Array:
        """
        Convert ellipsoidal heights to heights of this reference.

        Parameters
        ----------
        latitude : array_like
            Geodetic latitudes in degrees, shape (N,).
        longitude : array_like
            Longitudes in degrees, shape (N,).
        heights : array_like
            Ellipsoidal heights in meters, shape (N,).

        Returns
        -------
        Float64Array
            Heights of this reference in meters, shape (N,).

        Raises
        ------
        ValueError
            If the arrays are not 1D of one shape or a place lies outside the geoid.
        """
        values = self._heights(latitude, longitude, heights)
        return values - self._geoid_heights(latitude, longitude)

    def _geoid_heights(
        self, latitude: npt.ArrayLike, longitude: npt.ArrayLike
    ) -> Float64Array:
        """Return the geoid heights, zero for ellipsoidal heights."""
        latitudes = np.asarray(latitude, dtype=np.float64)
        if self.geoid is None:
            return np.zeros(latitudes.shape)
        return self.geoid.heights(latitudes, np.asarray(longitude, dtype=np.float64))

    @staticmethod
    def _heights(
        latitude: npt.ArrayLike, longitude: npt.ArrayLike, heights: npt.ArrayLike
    ) -> Float64Array:
        """Validate places and heights of one 1D shape."""
        latitudes = np.asarray(latitude, dtype=np.float64)
        longitudes = np.asarray(longitude, dtype=np.float64)
        values = np.asarray(heights, dtype=np.float64)
        if (
            latitudes.ndim != 1
            or latitudes.shape != longitudes.shape
            or latitudes.shape != values.shape
        ):
            raise ValueError(
                "latitude, longitude, and heights must be 1D arrays of one shape, "
                + f"got {latitudes.shape}, {longitudes.shape}, and {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("heights must be finite")
        return values
