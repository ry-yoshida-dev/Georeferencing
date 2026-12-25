from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray
from geo_coordinate import GeodeticCrs, GeodeticPosition

from ..frames import LocalPositions, OriginPlacement, TangentAxes, TangentFrame


@dataclass(frozen=True, eq=False)
class PositionPriors:
    """
    Measured positions of some images, such as GPS fixes, with their accuracy.

    Parameters
    ----------
    image_indices : IndexArray
        Image each position belongs to, shape (K,), distinct.
    position : GeodeticPosition
        Latitudes, longitudes, and ellipsoidal heights on ``geodetic_crs``, K entries.
    horizontal_sigma : Float64Array
        Positive standard deviation of the east and of the north component in meters,
        shape (K,).
    vertical_sigma : Float64Array
        Positive standard deviation of the height in meters, shape (K,); ``inf`` where
        no height was measured.
    geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
        Datum of ``position``.

    Raises
    ------
    ValueError
        If the shapes disagree, the indices repeat or are negative, or a standard
        deviation is not positive (or a horizontal one not finite).
    """

    image_indices: IndexArray
    position: GeodeticPosition
    horizontal_sigma: Float64Array
    vertical_sigma: Float64Array
    geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84

    def __post_init__(self) -> None:
        """Validate the shapes and accuracies."""
        count = len(self.position)
        if (
            self.image_indices.shape != (count,)
            or self.horizontal_sigma.shape != (count,)
            or self.vertical_sigma.shape != (count,)
        ):
            raise ValueError(
                f"image_indices and standard deviations must have shape ({count},), got "
                + f"{self.image_indices.shape}, {self.horizontal_sigma.shape}, "
                + f"and {self.vertical_sigma.shape}"
            )
        if (
            np.any(self.image_indices < 0)
            or len(np.unique(self.image_indices)) != count
        ):
            raise ValueError("image_indices must be distinct and non-negative")
        if not (
            np.all(np.isfinite(self.horizontal_sigma))
            and np.all(self.horizontal_sigma > 0.0)
        ):
            raise ValueError("horizontal_sigma must be positive and finite")
        if np.any(np.isnan(self.vertical_sigma)) or not np.all(
            self.vertical_sigma > 0.0
        ):
            raise ValueError("vertical_sigma must be positive")

    @property
    def count(self) -> int:
        """
        Return the number of images with a position.

        Returns
        -------
        int
            K.
        """
        return len(self.position)

    def tangent_frame(
        self,
        placement: OriginPlacement = OriginPlacement.MEDIAN,
        axes: TangentAxes = TangentAxes.EAST_NORTH_UP,
    ) -> TangentFrame:
        """
        Return a tangent frame centred among the positions.

        Parameters
        ----------
        placement : OriginPlacement, default OriginPlacement.MEDIAN
            How the origin is chosen; the median ignores a few wrong fixes.
        axes : TangentAxes, default TangentAxes.EAST_NORTH_UP
            Order and direction of the local axes.

        Returns
        -------
        TangentFrame
            The frame on ``geodetic_crs``.

        Raises
        ------
        ValueError
            If there is no position.
        """
        if self.count == 0:
            raise ValueError("a frame needs at least one position")
        return TangentFrame.around(self.position, placement, axes, self.geodetic_crs)

    def to_local(self, frame: TangentFrame) -> LocalPositions:
        """
        Express the positions and their accuracy in a tangent frame.

        Parameters
        ----------
        frame : TangentFrame
            A frame on ``geodetic_crs``.

        Returns
        -------
        LocalPositions
            Positions and information matrices, in the order of ``image_indices``.

        Raises
        ------
        ValueError
            If the frame is on another datum.
        """
        if frame.geodetic_crs is not self.geodetic_crs:
            raise ValueError(
                f"the frame is on {frame.geodetic_crs.label}, the priors on {self.geodetic_crs.label}"
            )
        return frame.local_positions(
            self.position, self.horizontal_sigma, self.vertical_sigma
        )
