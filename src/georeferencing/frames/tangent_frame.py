from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt
from array_type import Float64Array
from geo_coordinate import (
    EarthCenteredCoordinates,
    GeocentricConversion,
    GeoCoordinates,
    GeodeticCrs,
    GeodeticPosition,
)

from .east_north_up_basis import EastNorthUpBasis
from .local_positions import LocalPositions
from .origin_placement import OriginPlacement
from .tangent_axes import TangentAxes


@dataclass(frozen=True)
class TangentFrame:
    """
    A Cartesian frame in meters tangent to the ellipsoid at an origin.

    Local coordinates are Earth-centred coordinates moved to the origin and rotated
    into its east-north-up (or north-east-down) axes. The map is rigid and exact at
    any distance, so similarity transforms, distances, and angles computed in it are
    those of Earth-centred space; only the meaning of the axes as east, north, and up
    fades with distance from the origin, which is why accuracy is reported in the
    axes of each point (see `east_north_up_rotations`).

    Parameters
    ----------
    origin_latitude : float
        Geodetic latitude of the origin in degrees, within [-90, 90].
    origin_longitude : float
        Longitude of the origin in degrees, within [-180, 180].
    origin_height : float, default 0.0
        Height of the origin above the ellipsoid in meters.
    axes : TangentAxes, default TangentAxes.EAST_NORTH_UP
        Order and direction of the local axes.
    geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
        Datum of every geodetic position the frame converts; its ellipsoid defines
        the Earth-centred coordinates.

    Raises
    ------
    ValueError
        If the origin is not finite or out of range.
    """

    origin_latitude: float
    origin_longitude: float
    origin_height: float = 0.0
    axes: TangentAxes = TangentAxes.EAST_NORTH_UP
    geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84

    def __post_init__(self) -> None:
        """Validate the origin."""
        if not np.isfinite(
            [self.origin_latitude, self.origin_longitude, self.origin_height]
        ).all():
            raise ValueError("the origin must be finite")
        if not -90.0 <= self.origin_latitude <= 90.0:
            raise ValueError(
                f"origin_latitude must be within [-90, 90], got {self.origin_latitude}"
            )
        if not -180.0 <= self.origin_longitude <= 180.0:
            raise ValueError(
                f"origin_longitude must be within [-180, 180], got {self.origin_longitude}"
            )

    @classmethod
    def around(
        cls,
        position: GeodeticPosition,
        placement: OriginPlacement = OriginPlacement.CENTROID,
        axes: TangentAxes = TangentAxes.EAST_NORTH_UP,
        geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84,
    ) -> TangentFrame:
        """
        Build a frame whose origin lies among geodetic positions.

        Parameters
        ----------
        position : GeodeticPosition
            At least one position on ``geodetic_crs``.
        placement : OriginPlacement, default OriginPlacement.CENTROID
            How the origin is chosen from the positions.
        axes : TangentAxes, default TangentAxes.EAST_NORTH_UP
            Order and direction of the local axes.
        geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
            Datum of the positions.

        Returns
        -------
        TangentFrame
            The frame.

        Raises
        ------
        ValueError
            If ``position`` is empty.
        """
        conversion = GeocentricConversion(geodetic_crs.ellipsoid)
        points = conversion.position_to_earth_centered(position).points
        origin = conversion.to_geodetic(
            EarthCenteredCoordinates.from_points(placement.locate(points)[np.newaxis])
        )
        return cls(
            origin_latitude=float(origin.coordinates.latitude.degree.reshape(())),
            origin_longitude=float(origin.coordinates.longitude.degree.reshape(())),
            origin_height=float(origin.ellipsoidal_height.reshape(())),
            axes=axes,
            geodetic_crs=geodetic_crs,
        )

    @cached_property
    def conversion(self) -> GeocentricConversion:
        """
        Return the conversion between geodetic positions and Earth-centred coordinates.

        Returns
        -------
        GeocentricConversion
            The conversion on the ellipsoid of ``geodetic_crs``.
        """
        return GeocentricConversion(self.geodetic_crs.ellipsoid)

    @cached_property
    def origin_earth_centered(self) -> Float64Array:
        """
        Return the Earth-centred coordinates of the origin.

        Returns
        -------
        Float64Array
            X, Y, and Z in meters, shape (3,).
        """
        position = GeodeticPosition(
            coordinates=GeoCoordinates.from_degrees(
                latitude=np.array([self.origin_latitude]),
                longitude=np.array([self.origin_longitude]),
            ),
            ellipsoidal_height=np.array([self.origin_height]),
        )
        return self.conversion.position_to_earth_centered(position).points.reshape(3)

    @cached_property
    def rotation(self) -> Float64Array:
        """
        Return the rotation from Earth-centred axes to the local axes.

        Returns
        -------
        Float64Array
            Rotation matrix ``R`` with ``local = R @ (X - origin)``, shape (3, 3).
        """
        basis = EastNorthUpBasis.at([self.origin_latitude], [self.origin_longitude])
        return self.axes.from_east_north_up @ basis.matrices.reshape(3, 3).T

    def from_earth_centered(self, points: npt.ArrayLike) -> Float64Array:
        """
        Convert Earth-centred coordinates to local coordinates.

        Parameters
        ----------
        points : array_like
            X, Y, and Z in meters, shape (..., 3).

        Returns
        -------
        Float64Array
            Local coordinates in meters, shape (..., 3).
        """
        values = self._points(points)
        return (values - self.origin_earth_centered) @ self.rotation.T

    def to_earth_centered(self, points: npt.ArrayLike) -> Float64Array:
        """
        Convert local coordinates to Earth-centred coordinates.

        Parameters
        ----------
        points : array_like
            Local coordinates in meters, shape (..., 3).

        Returns
        -------
        Float64Array
            X, Y, and Z in meters, shape (..., 3).
        """
        values = self._points(points)
        return values @ self.rotation + self.origin_earth_centered

    def from_geodetic(self, position: GeodeticPosition) -> Float64Array:
        """
        Convert geodetic positions on ``geodetic_crs`` to local coordinates.

        Parameters
        ----------
        position : GeodeticPosition
            Latitudes, longitudes, and ellipsoidal heights.

        Returns
        -------
        Float64Array
            Local coordinates in meters, shape (N, 3).
        """
        return self.from_earth_centered(
            self.conversion.position_to_earth_centered(position).points
        )

    def to_geodetic(self, points: npt.ArrayLike) -> GeodeticPosition:
        """
        Convert local coordinates to geodetic positions on ``geodetic_crs``.

        Parameters
        ----------
        points : array_like
            Local coordinates in meters, shape (N, 3).

        Returns
        -------
        GeodeticPosition
            Latitudes, longitudes, and ellipsoidal heights.

        Raises
        ------
        ValueError
            If ``points`` does not have shape (N, 3).
        """
        values = self._points(points)
        if values.ndim != 2:
            raise ValueError(f"points must have shape (N, 3), got {values.shape}")
        return self.conversion.to_geodetic(
            EarthCenteredCoordinates.from_points(self.to_earth_centered(values))
        )

    def east_north_up_rotations(self, position: GeodeticPosition) -> Float64Array:
        """
        Return the rotations from the east-north-up axes of each position to the local axes.

        Parameters
        ----------
        position : GeodeticPosition
            The places whose own east, north, and up are wanted.

        Returns
        -------
        Float64Array
            Rotations with shape (N, 3, 3) mapping each place's east-north-up vectors
            to local vectors.
        """
        basis = EastNorthUpBasis.at(
            position.coordinates.latitude.degree, position.coordinates.longitude.degree
        )
        return self.rotation @ basis.matrices

    def local_positions(
        self,
        position: GeodeticPosition,
        horizontal_sigma: npt.ArrayLike,
        vertical_sigma: npt.ArrayLike,
    ) -> LocalPositions:
        """
        Convert measured geodetic positions to local positions with their information.

        Each measurement is an independent Gaussian in the east-north-up axes of its
        own place, with the same standard deviation east and north; it is rotated
        exactly into the local axes.

        Parameters
        ----------
        position : GeodeticPosition
            Measured latitudes, longitudes, and ellipsoidal heights.
        horizontal_sigma : array_like
            Positive standard deviation of the east and of the north component in
            meters, shape (N,).
        vertical_sigma : array_like
            Positive standard deviation of the height in meters, shape (N,);
            ``inf`` where the height is not measured.

        Returns
        -------
        LocalPositions
            Local positions and information matrices.

        Raises
        ------
        ValueError
            If the standard deviations do not have shape (N,), are not positive, or a
            horizontal one is infinite.
        """
        count = len(position)
        horizontal = np.asarray(horizontal_sigma, dtype=np.float64)
        vertical = np.asarray(vertical_sigma, dtype=np.float64)
        if horizontal.shape != (count,) or vertical.shape != (count,):
            raise ValueError(
                f"standard deviations must have shape ({count},), "
                + f"got {horizontal.shape} and {vertical.shape}"
            )
        if not (np.all(np.isfinite(horizontal)) and np.all(horizontal > 0.0)):
            raise ValueError("horizontal_sigma must be positive and finite")
        if np.any(np.isnan(vertical)) or not np.all(vertical > 0.0):
            raise ValueError("vertical_sigma must be positive")
        precision = np.zeros((count, 3, 3))
        precision[:, 0, 0] = precision[:, 1, 1] = 1.0 / horizontal**2
        precision[:, 2, 2] = 1.0 / vertical**2
        rotations = self.east_north_up_rotations(position)
        information = rotations @ precision @ np.swapaxes(rotations, 1, 2)
        information = 0.5 * (information + np.swapaxes(information, 1, 2))
        return LocalPositions(
            positions=self.from_geodetic(position), information=information
        )

    @staticmethod
    def _points(points: npt.ArrayLike) -> Float64Array:
        """Validate coordinates with a last axis of three."""
        values = np.asarray(points, dtype=np.float64)
        if values.ndim == 0 or values.shape[-1] != 3:
            raise ValueError(f"points must have shape (..., 3), got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("points must be finite")
        return values
