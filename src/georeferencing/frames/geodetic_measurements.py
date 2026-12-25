from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from geo_coordinate import (
    DatumTransformation,
    GeodeticCrs,
    GeodeticPosition,
    LocalTangentPlane,
    OriginPlacement,
    TangentAxes,
)

from ..reference import VerticalReference
from .local_positions import LocalPositions


@dataclass(frozen=True, eq=False)
class GeodeticMeasurements:
    """
    Measured geodetic positions with the accuracy of each measurement.

    Each measurement is an independent Gaussian in the east-north-up axes of its own
    place, with the same standard deviation east and north, as GNSS fixes and
    surveys are specified. A component that was not measured has an infinite
    standard deviation, so it carries no information: a GPS fix without altitude, a
    point surveyed horizontally only, or a levelling benchmark known only in height.

    Parameters
    ----------
    position : GeodeticPosition
        Latitudes, longitudes, and ellipsoidal heights on ``geodetic_crs``, N entries.
    horizontal_sigma : Float64Array
        Positive standard deviation of the east and of the north component in
        meters, shape (N,); ``inf`` where only the height was measured, so the
        stored latitude and longitude are a placeholder.
    vertical_sigma : Float64Array
        Positive standard deviation of the height in meters, shape (N,); ``inf``
        where no height was measured, so the stored height is a placeholder.
    geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
        Datum of ``position``.

    Raises
    ------
    ValueError
        If the standard deviations are misshapen, not positive, or both infinite.
    """

    position: GeodeticPosition
    horizontal_sigma: Float64Array
    vertical_sigma: Float64Array
    geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84

    def __post_init__(self) -> None:
        """Validate the standard deviations."""
        self.validate_standard_deviations(
            self.horizontal_sigma, self.vertical_sigma, len(self.position)
        )

    @staticmethod
    def validate_standard_deviations(
        horizontal_sigma: Float64Array, vertical_sigma: Float64Array, count: int
    ) -> None:
        """
        Check horizontal and vertical standard deviations of measurements.

        Parameters
        ----------
        horizontal_sigma : Float64Array
            Standard deviations that must be positive or ``inf``, shape (count,).
        vertical_sigma : Float64Array
            Standard deviations that must be positive or ``inf``, shape (count,).
        count : int
            Number of measurements.

        Raises
        ------
        ValueError
            If a shape is not (count,), a value is not positive, or a measurement
            has neither a horizontal nor a vertical standard deviation.
        """
        if horizontal_sigma.shape != (count,) or vertical_sigma.shape != (count,):
            raise ValueError(
                f"standard deviations must have shape ({count},), "
                + f"got {horizontal_sigma.shape} and {vertical_sigma.shape}"
            )
        if not np.all(horizontal_sigma > 0.0):
            raise ValueError("horizontal_sigma must be positive")
        if not np.all(vertical_sigma > 0.0):
            raise ValueError("vertical_sigma must be positive")
        if np.any(np.isinf(horizontal_sigma) & np.isinf(vertical_sigma)):
            raise ValueError(
                "every measurement needs a finite horizontal_sigma or vertical_sigma"
            )

    @property
    def count(self) -> int:
        """
        Return the number of measurements.

        Returns
        -------
        int
            N.
        """
        return len(self.position)

    @property
    def is_horizontal_measured(self) -> BoolArray:
        """
        Return whether each measurement has a latitude and longitude.

        Returns
        -------
        BoolArray
            ``True`` where the horizontal standard deviation is finite, shape (N,).
        """
        return np.isfinite(self.horizontal_sigma)

    @property
    def is_height_measured(self) -> BoolArray:
        """
        Return whether each measurement has a height.

        Returns
        -------
        BoolArray
            ``True`` where the vertical standard deviation is finite, shape (N,).
        """
        return np.isfinite(self.vertical_sigma)

    def on(self, geodetic_crs: GeodeticCrs) -> GeodeticMeasurements:
        """
        Return the measurements on another datum.

        Latitudes and longitudes pass through GeoCoordinate's datum transformation;
        heights and accuracies are carried over, which datums on one ellipsoid
        allow (see `VerticalReference`).

        Parameters
        ----------
        geodetic_crs : GeodeticCrs
            Datum of the result.

        Returns
        -------
        GeodeticMeasurements
            The same measurements on ``geodetic_crs``.

        Raises
        ------
        ValueError
            If the datums are on different ellipsoids.
        RuntimeError
            If no datum transformation of known accuracy joins the datums.
        """
        if geodetic_crs is self.geodetic_crs:
            return self
        VerticalReference.ellipsoidal().check_ellipsoid(self.geodetic_crs, geodetic_crs)
        coordinates = DatumTransformation(self.geodetic_crs, geodetic_crs).transform(
            self.position.coordinates
        )
        return GeodeticMeasurements(
            GeodeticPosition(coordinates, self.position.ellipsoidal_height),
            self.horizontal_sigma,
            self.vertical_sigma,
            geodetic_crs,
        )

    def tangent_frame(
        self,
        placement: OriginPlacement = OriginPlacement.CENTROID,
        axes: TangentAxes = TangentAxes.EAST_NORTH_UP,
    ) -> LocalTangentPlane:
        """
        Return a local tangent plane centred among the measurements.

        Parameters
        ----------
        placement : OriginPlacement, default OriginPlacement.CENTROID
            How the origin is chosen.
        axes : TangentAxes, default TangentAxes.EAST_NORTH_UP
            Order and direction of the local axes.

        Returns
        -------
        LocalTangentPlane
            The plane on ``geodetic_crs``.

        Raises
        ------
        ValueError
            If there is no measurement.
        """
        if self.count == 0:
            raise ValueError("a frame needs at least one measurement")
        return LocalTangentPlane.around(
            self.position, placement, axes, geodetic_crs=self.geodetic_crs
        )

    def to_local(self, frame: LocalTangentPlane) -> LocalPositions:
        """
        Express the measurements and their accuracy in a local tangent plane.

        The accuracy of each measurement is rotated exactly from the east-north-up
        axes of its own place into the local axes.

        Parameters
        ----------
        frame : LocalTangentPlane
            A plane on ``geodetic_crs``.

        Returns
        -------
        LocalPositions
            Positions and information matrices.

        Raises
        ------
        ValueError
            If the plane is on another datum or on none.
        """
        if frame.geodetic_crs is not self.geodetic_crs:
            datum = (
                "no datum" if frame.geodetic_crs is None else frame.geodetic_crs.label
            )
            raise ValueError(
                f"the frame is on {datum}, the measurements on {self.geodetic_crs.label}"
            )
        precision = np.zeros((self.count, 3, 3))
        precision[:, 0, 0] = precision[:, 1, 1] = 1.0 / self.horizontal_sigma**2
        precision[:, 2, 2] = 1.0 / self.vertical_sigma**2
        rotations = frame.east_north_up_rotations(self.position.coordinates)
        information = rotations @ precision @ np.swapaxes(rotations, 1, 2)
        information = 0.5 * (information + np.swapaxes(information, 1, 2))
        return LocalPositions(
            positions=frame.to_local(self.position), information=information
        )

    def east_north_up_errors(
        self, frame: LocalTangentPlane, estimated: Float64Array
    ) -> Float64Array:
        """
        Return the errors of estimated positions in the axes of each measurement.

        Parameters
        ----------
        frame : LocalTangentPlane
            A plane on ``geodetic_crs``.
        estimated : Float64Array
            Estimated positions in local coordinates of ``frame``, shape (N, 3).

        Returns
        -------
        Float64Array
            Estimated minus measured positions east, north, and up at each measured
            place in meters, shape (N, 3).

        Raises
        ------
        ValueError
            If ``estimated`` is not of shape (N, 3), or the plane is on another
            datum or on none.
        """
        if estimated.shape != (self.count, 3):
            raise ValueError(
                f"estimated must have shape ({self.count}, 3), got {estimated.shape}"
            )
        measured = self.to_local(frame).positions
        rotations = frame.east_north_up_rotations(self.position.coordinates)
        return (
            np.swapaxes(rotations, 1, 2) @ (estimated - measured)[:, :, np.newaxis]
        )[:, :, 0]

    def east_north_up_sigmas(
        self, frame: LocalTangentPlane, covariances: Float64Array | None
    ) -> Float64Array:
        """
        Return standard deviations of estimated positions in the axes of each measurement.

        Parameters
        ----------
        frame : LocalTangentPlane
            The plane the covariances are expressed in.
        covariances : Float64Array | None
            Covariances of the estimated positions in local coordinates, shape
            (N, 3, 3), or ``None`` when they are unknown.

        Returns
        -------
        Float64Array
            Standard deviations east, north, and up at each measured place in
            meters, shape (N, 3); NaN when the covariances are unknown.

        Raises
        ------
        ValueError
            If ``covariances`` is not of shape (N, 3, 3).
        """
        if covariances is None:
            return np.full((self.count, 3), np.nan)
        if covariances.shape != (self.count, 3, 3):
            raise ValueError(
                f"covariances must have shape ({self.count}, 3, 3), "
                + f"got {covariances.shape}"
            )
        rotations = frame.east_north_up_rotations(self.position.coordinates)
        local = np.swapaxes(rotations, 1, 2) @ covariances @ rotations
        return np.sqrt(np.maximum(np.diagonal(local, axis1=1, axis2=2), 0.0))
