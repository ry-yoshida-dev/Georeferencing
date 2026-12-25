from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from .residual_statistics import ResidualStatistics


@dataclass(frozen=True, eq=False)
class PointResiduals:
    """
    Errors of georeferenced points against their surveyed positions.

    Each error is the estimated minus the surveyed position, in the east, north,
    and up axes of the surveyed point itself, as photogrammetry reports list them.

    Parameters
    ----------
    names : tuple[str, ...]
        Label of each point, N entries.
    errors : Float64Array
        East, north, and up errors in meters, shape (N, 3).
    predicted_sigma : Float64Array
        Standard deviations east, north, and up in meters that the fit predicts for
        each estimated position from the stated accuracy of its measurements, shape
        (N, 3), NaN when the fit leaves them undetermined. Multiply by the square
        root of the variance factor of the fit for those its residuals support.
    is_horizontal_measured : BoolArray
        Whether each horizontal position was surveyed, shape (N,); the east and
        north errors of the others are meaningless.
    is_height_measured : BoolArray
        Whether each height was surveyed, shape (N,); the up error of the others is
        meaningless.
    is_inlier : BoolArray
        Whether each point agrees with the fit, shape (N,); rejected control points
        are listed but left out of the statistics.

    Raises
    ------
    ValueError
        If the arrays do not have one row per name.
    """

    names: tuple[str, ...]
    errors: Float64Array
    predicted_sigma: Float64Array
    is_horizontal_measured: BoolArray
    is_height_measured: BoolArray
    is_inlier: BoolArray

    def __post_init__(self) -> None:
        """Validate the shapes."""
        count = len(self.names)
        if self.errors.shape != (count, 3):
            raise ValueError(
                f"errors must have shape ({count}, 3), got {self.errors.shape}"
            )
        if self.predicted_sigma.shape != (count, 3):
            raise ValueError(
                f"predicted_sigma must have shape ({count}, 3), "
                + f"got {self.predicted_sigma.shape}"
            )
        masks = (self.is_horizontal_measured, self.is_height_measured, self.is_inlier)
        if any(mask.shape != (count,) for mask in masks):
            raise ValueError(
                "is_horizontal_measured, is_height_measured, and is_inlier must have "
                + f"shape ({count},)"
            )

    @property
    def statistics(self) -> ResidualStatistics | None:
        """
        Return the summary of the errors of the inliers.

        Returns
        -------
        ResidualStatistics | None
            The summary, or ``None`` when there is no inlier, such as when no check
            point was surveyed.
        """
        if not np.any(self.is_inlier):
            return None
        return ResidualStatistics.from_errors(
            self.errors[self.is_inlier],
            self.is_height_measured[self.is_inlier],
            self.is_horizontal_measured[self.is_inlier],
        )
