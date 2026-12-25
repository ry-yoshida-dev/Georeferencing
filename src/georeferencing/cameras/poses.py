from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ..reference import SpatialReference
from .angle_convention import CameraAngleConvention
from .map_north import MapNorth


@dataclass(frozen=True, eq=False)
class MapCameraPoses:
    """
    Positions and attitudes of cameras in a map CRS.

    Parameters
    ----------
    positions : Float64Array
        Camera centres in world coordinates of ``spatial_reference``, shape (N, 3).
    rotations : Float64Array
        Rotations from the axes of each camera (x right, y down, z forward) to the
        east, north, and up at its centre, north being ``north``, shape (N, 3, 3).
    spatial_reference : SpatialReference
        CRS and height reference of ``positions``.
    north : MapNorth
        North of the horizontal axes of ``rotations``.

    Raises
    ------
    ValueError
        If the shapes disagree or a value is not finite.
    """

    positions: Float64Array
    rotations: Float64Array
    spatial_reference: SpatialReference
    north: MapNorth

    def __post_init__(self) -> None:
        """Validate the shapes."""
        count = len(self.positions)
        if self.positions.shape != (count, 3) or self.rotations.shape != (count, 3, 3):
            raise ValueError(
                "positions and rotations must have shapes (N, 3) and (N, 3, 3), "
                + f"got {self.positions.shape} and {self.rotations.shape}"
            )
        if not (
            np.all(np.isfinite(self.positions)) and np.all(np.isfinite(self.rotations))
        ):
            raise ValueError("positions and rotations must be finite")

    @property
    def count(self) -> int:
        """
        Return the number of cameras.

        Returns
        -------
        int
            N.
        """
        return len(self.positions)

    def angles(self, convention: CameraAngleConvention) -> Float64Array:
        """
        Return the attitude of every camera as three angles.

        Parameters
        ----------
        convention : CameraAngleConvention
            Which angles, such as omega, phi, and kappa.

        Returns
        -------
        Float64Array
            The angles in degrees, shape (N, 3).
        """
        return convention.angles(self.rotations)
