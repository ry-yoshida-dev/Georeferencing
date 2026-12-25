from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from geo_coordinate import (
    GeodeticCrs,
    LocalTangentPlane,
    OriginPlacement,
    TangentAxes,
)

from ..frames import GeodeticMeasurements, LocalPositions


@dataclass(frozen=True, eq=False)
class PositionPriors:
    """
    Measured positions of some images, such as GPS fixes, with their accuracy.

    Parameters
    ----------
    image_indices : IndexArray
        Image each measurement belongs to, shape (K,), distinct and non-negative.
    measurements : GeodeticMeasurements
        Positions and standard deviations, K entries.

    Raises
    ------
    ValueError
        If the indices do not have one entry per measurement, repeat, or are negative.
    """

    image_indices: IndexArray
    measurements: GeodeticMeasurements

    def __post_init__(self) -> None:
        """Validate the indices."""
        count = self.measurements.count
        if self.image_indices.shape != (count,):
            raise ValueError(
                f"image_indices must have shape ({count},), got {self.image_indices.shape}"
            )
        if (
            np.any(self.image_indices < 0)
            or len(np.unique(self.image_indices)) != count
        ):
            raise ValueError("image_indices must be distinct and non-negative")

    @property
    def count(self) -> int:
        """
        Return the number of images with a position.

        Returns
        -------
        int
            K.
        """
        return self.measurements.count

    def on(self, geodetic_crs: GeodeticCrs) -> PositionPriors:
        """
        Return the priors on another datum, such as that of the control points.

        Parameters
        ----------
        geodetic_crs : GeodeticCrs
            Datum of the result.

        Returns
        -------
        PositionPriors
            The same priors on ``geodetic_crs``.

        Raises
        ------
        ValueError
            If the datums are on different ellipsoids.
        RuntimeError
            If no datum transformation of known accuracy joins the datums.
        """
        return PositionPriors(self.image_indices, self.measurements.on(geodetic_crs))

    def tangent_frame(
        self,
        placement: OriginPlacement = OriginPlacement.MEDIAN,
        axes: TangentAxes = TangentAxes.EAST_NORTH_UP,
    ) -> LocalTangentPlane:
        """
        Return a local tangent plane centred among the positions.

        Parameters
        ----------
        placement : OriginPlacement, default OriginPlacement.MEDIAN
            How the origin is chosen; the median ignores a few wrong fixes.
        axes : TangentAxes, default TangentAxes.EAST_NORTH_UP
            Order and direction of the local axes.

        Returns
        -------
        LocalTangentPlane
            The plane on the datum of the measurements.

        Raises
        ------
        ValueError
            If there is no position.
        """
        return self.measurements.tangent_frame(placement, axes)

    def to_local(self, frame: LocalTangentPlane) -> LocalPositions:
        """
        Express the positions and their accuracy in a local tangent plane.

        Parameters
        ----------
        frame : LocalTangentPlane
            A plane on the datum of the measurements.

        Returns
        -------
        LocalPositions
            Positions and information matrices, in the order of ``image_indices``.

        Raises
        ------
        ValueError
            If the plane is on another datum or on none.
        """
        return self.measurements.to_local(frame)
