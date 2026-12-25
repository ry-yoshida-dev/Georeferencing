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
    is_height_measured: BoolArray
    is_inlier: BoolArray

    def __post_init__(self) -> None:
        """Validate the shapes."""
        count = len(self.names)
        if self.errors.shape != (count, 3):
            raise ValueError(
                f"errors must have shape ({count}, 3), got {self.errors.shape}"
            )
        if self.is_height_measured.shape != (count,) or self.is_inlier.shape != (
            count,
        ):
            raise ValueError(
                f"is_height_measured and is_inlier must have shape ({count},)"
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
            self.errors[self.is_inlier], self.is_height_measured[self.is_inlier]
        )
