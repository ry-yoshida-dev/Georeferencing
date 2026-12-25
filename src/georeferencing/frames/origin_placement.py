from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import Float64Array


class OriginPlacement(Enum):
    """
    Where a tangent frame built around a set of positions puts its origin.

    The origin is placed in Earth-centred coordinates and then moved to the
    latitude, longitude, and ellipsoidal height of that point, so the frame is
    tangent to the ellipsoid right under the positions.

    Attributes
    ----------
    CENTROID : OriginPlacement
        The mean of the positions. The default: it keeps local coordinates as small
        as possible on average.
    MEDIAN : OriginPlacement
        The coordinate-wise median of the positions, which a minority of gross
        errors, such as wrong GPS fixes, cannot pull away.
    """

    CENTROID = "centroid"
    MEDIAN = "median"

    def locate(self, points: Float64Array) -> Float64Array:
        """
        Return the origin of a set of Earth-centred points.

        Parameters
        ----------
        points : Float64Array
            Earth-centred coordinates in meters, shape (N, 3) with N >= 1.

        Returns
        -------
        Float64Array
            The origin, shape (3,).

        Raises
        ------
        ValueError
            If ``points`` is not a non-empty (N, 3) array.
        """
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError(
                f"points must have shape (N, 3) with N >= 1, got {points.shape}"
            )
        match self:
            case OriginPlacement.CENTROID:
                return np.mean(points, axis=0)
            case OriginPlacement.MEDIAN:
                return np.median(points, axis=0)
