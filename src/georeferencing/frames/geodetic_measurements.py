from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from geo_coordinate import (
    GeodeticCrs,
    GeodeticPosition,
    LocalTangentPlane,
    OriginPlacement,
    TangentAxes,
)

from .local_positions import LocalPositions


@dataclass(frozen=True, eq=False)
class GeodeticMeasurements:
    """
    Measured geodetic positions with the accuracy of each measurement.

    Each measurement is an independent Gaussian in the east-north-up axes of its own
    place, with the same standard deviation east and north, as GNSS fixes and
    surveys are specified.

    Parameters
    ----------
    position : GeodeticPosition
        Latitudes, longitudes, and ellipsoidal heights on ``geodetic_crs``, N entries.
    horizontal_sigma : Float64Array
        Positive, finite standard deviation of the east and of the north component in
        meters, shape (N,).
    vertical_sigma : Float64Array
        Positive standard deviation of the height in meters, shape (N,); ``inf``
        where no height was measured, so the stored height is a placeholder.
    geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
        Datum of ``position``.

    Raises
    ------
    ValueError
        If the standard deviations are misshapen or out of range.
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
            Standard deviations that must be positive and finite, shape (count,).
        vertical_sigma : Float64Array
            Standard deviations that must be positive or ``inf``, shape (count,).
        count : int
            Number of measurements.

        Raises
        ------
        ValueError
            If a shape is not (count,) or a value is out of range.
        """
        if horizontal_sigma.shape != (count,) or vertical_sigma.shape != (count,):
            raise ValueError(
                f"standard deviations must have shape ({count},), "
                + f"got {horizontal_sigma.shape} and {vertical_sigma.shape}"
            )
        if not (
            np.all(np.isfinite(horizontal_sigma)) and np.all(horizontal_sigma > 0.0)
        ):
            raise ValueError("horizontal_sigma must be positive and finite")
        if np.any(np.isnan(vertical_sigma)) or not np.all(vertical_sigma > 0.0):
            raise ValueError("vertical_sigma must be positive")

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
    def is_height_measured(self) -> BoolArray:
        """
        Return whether each measurement has a height.

        Returns
        -------
        BoolArray
            ``True`` where the vertical standard deviation is finite, shape (N,).
        """
        return np.isfinite(self.vertical_sigma)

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
