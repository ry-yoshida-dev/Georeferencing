from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class EastNorthUpBasis:
    """
    East, north, and up directions at many places, as Earth-centred unit vectors.

    Each matrix holds the east, north, and up directions of one place as its columns,
    so it maps vectors from that place's east-north-up axes to Earth-centred axes. Up
    is the ellipsoid normal, which depends only on the geodetic latitude and
    longitude, so the basis is exact on any ellipsoid.

    Parameters
    ----------
    matrices : Float64Array
        Rotations with shape (N, 3, 3).

    Raises
    ------
    ValueError
        If ``matrices`` does not have shape (N, 3, 3).
    """

    matrices: Float64Array

    def __post_init__(self) -> None:
        """Validate the shape."""
        if self.matrices.ndim != 3 or self.matrices.shape[1:] != (3, 3):
            raise ValueError(
                f"matrices must have shape (N, 3, 3), got {self.matrices.shape}"
            )

    @classmethod
    def at(cls, latitude: npt.ArrayLike, longitude: npt.ArrayLike) -> EastNorthUpBasis:
        """
        Build the bases at geodetic latitudes and longitudes.

        Parameters
        ----------
        latitude : array_like
            Geodetic latitudes in degrees, shape (N,).
        longitude : array_like
            Longitudes in degrees, shape (N,).

        Returns
        -------
        EastNorthUpBasis
            One basis per place.

        Raises
        ------
        ValueError
            If the arrays are not 1D of the same shape or are not finite.
        """
        latitude_radian = np.radians(np.asarray(latitude, dtype=np.float64))
        longitude_radian = np.radians(np.asarray(longitude, dtype=np.float64))
        if latitude_radian.ndim != 1 or latitude_radian.shape != longitude_radian.shape:
            raise ValueError(
                "latitude and longitude must be 1D arrays of the same shape, "
                + f"got {latitude_radian.shape} and {longitude_radian.shape}"
            )
        if not (
            np.all(np.isfinite(latitude_radian))
            and np.all(np.isfinite(longitude_radian))
        ):
            raise ValueError("latitude and longitude must be finite")
        sin_latitude, cos_latitude = np.sin(latitude_radian), np.cos(latitude_radian)
        sin_longitude, cos_longitude = (
            np.sin(longitude_radian),
            np.cos(longitude_radian),
        )
        zero = np.zeros_like(latitude_radian)
        east = np.stack([-sin_longitude, cos_longitude, zero], axis=-1)
        north = np.stack(
            [
                -sin_latitude * cos_longitude,
                -sin_latitude * sin_longitude,
                cos_latitude,
            ],
            axis=-1,
        )
        up = np.stack(
            [cos_latitude * cos_longitude, cos_latitude * sin_longitude, sin_latitude],
            axis=-1,
        )
        return cls(matrices=np.stack([east, north, up], axis=-1))

    @property
    def count(self) -> int:
        """
        Return the number of places.

        Returns
        -------
        int
            N.
        """
        return len(self.matrices)

    def to_east_north_up(self, vectors: npt.ArrayLike) -> Float64Array:
        """
        Express Earth-centred vectors in the east-north-up axes of their places.

        Parameters
        ----------
        vectors : array_like
            One Earth-centred vector per place, shape (N, 3).

        Returns
        -------
        Float64Array
            East, north, and up components, shape (N, 3).

        Raises
        ------
        ValueError
            If ``vectors`` does not have shape (N, 3).
        """
        values = self._vectors(vectors)
        return (np.swapaxes(self.matrices, 1, 2) @ values[:, :, np.newaxis])[:, :, 0]

    def from_east_north_up(self, vectors: npt.ArrayLike) -> Float64Array:
        """
        Express east-north-up vectors of each place in Earth-centred axes.

        Parameters
        ----------
        vectors : array_like
            East, north, and up components per place, shape (N, 3).

        Returns
        -------
        Float64Array
            Earth-centred vectors, shape (N, 3).

        Raises
        ------
        ValueError
            If ``vectors`` does not have shape (N, 3).
        """
        values = self._vectors(vectors)
        return (self.matrices @ values[:, :, np.newaxis])[:, :, 0]

    def _vectors(self, vectors: npt.ArrayLike) -> Float64Array:
        """Validate one vector per place."""
        values = np.asarray(vectors, dtype=np.float64)
        if values.shape != (self.count, 3):
            raise ValueError(
                f"vectors must have shape ({self.count}, 3), got {values.shape}"
            )
        return values
