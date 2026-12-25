from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import Float64Array


class TangentAxes(Enum):
    """
    Order and direction of the axes of a frame tangent to the ellipsoid.

    Both conventions are right-handed and differ only by a fixed change of axes, so
    either one describes the same rigid frame.

    Attributes
    ----------
    EAST_NORTH_UP : TangentAxes
        East, north, and up along the ellipsoid normal (ENU). The default: the usual
        frame of surveying, photogrammetry, and GIS, where heights grow along the
        third axis.
    NORTH_EAST_DOWN : TangentAxes
        North, east, and down (NED), the frame of aircraft and drone navigation.
    """

    EAST_NORTH_UP = "east_north_up"
    NORTH_EAST_DOWN = "north_east_down"

    @property
    def from_east_north_up(self) -> Float64Array:
        """
        Return the rotation that maps east-north-up vectors onto these axes.

        Returns
        -------
        Float64Array
            Orthogonal matrix with determinant +1, shape (3, 3).
        """
        match self:
            case TangentAxes.EAST_NORTH_UP:
                return np.eye(3)
            case TangentAxes.NORTH_EAST_DOWN:
                return np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

    @property
    def up(self) -> Float64Array:
        """
        Return the direction of the ellipsoid normal at the origin in these axes.

        Returns
        -------
        Float64Array
            Unit vector with shape (3,), ``[0, 0, 1]`` or ``[0, 0, -1]``.
        """
        return self.from_east_north_up[:, 2].copy()
