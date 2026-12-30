from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from camera_parameter import BatchExtrinsic
from rotation import SingleRotation


def _no_offset() -> Float64Array:
    """Return an antenna at the projection centre."""
    return np.zeros(3)


@dataclass(frozen=True, eq=False)
class AntennaLeverArm:
    """
    Offset of the GNSS antenna from the projection centre of the camera.

    A receiver measures the position of its antenna, which on a drone or a vehicle
    sits centimeters to meters from the camera. The offset is fixed in the axes of
    the camera, so the antenna of each image lies at its camera centre plus the
    offset rotated by the camera's attitude; in a reconstruction it is further
    divided by the scale of the georeference, which is why fits that use it
    alternate with recomputing the antenna until the scale settles.

    Parameters
    ----------
    offset : Float64Array, default zeros
        Position of the antenna phase centre in the camera frame of the
        reconstruction in meters, shape (3,), in the axes convention of its cameras
        (x right, y down, z forward for OpenCV cameras).
    iterations : int, default 10
        Largest number of fits, after a first one on the camera centres, that place
        the antennas by the scale the earlier ones lead to.
    tolerance : float, default 1e-9
        Relative change of the scale at which the fits stop.

    Raises
    ------
    ValueError
        If ``offset`` is not a finite array of shape (3,), ``iterations`` is below
        one, or ``tolerance`` is not positive.
    """

    offset: Float64Array = field(default_factory=_no_offset)
    iterations: int = 10
    tolerance: float = 1e-9

    def __post_init__(self) -> None:
        """Validate the offset and the iteration settings."""
        if self.offset.shape != (3,) or not np.all(np.isfinite(self.offset)):
            raise ValueError(
                f"offset must be a finite array of shape (3,), got {self.offset.shape}"
            )
        if self.iterations < 1:
            raise ValueError(f"iterations must be at least 1, got {self.iterations}")
        if not self.tolerance > 0.0:
            raise ValueError(f"tolerance must be positive, got {self.tolerance}")

    @property
    def is_centered(self) -> bool:
        """
        Whether the antenna sits at the projection centre.

        Returns
        -------
        bool
            ``True`` when the offset is zero.
        """
        return not bool(np.any(self.offset))

    def antenna_points[S: SingleRotation](
        self, extrinsic: BatchExtrinsic[S], scale: float
    ) -> Float64Array:
        """
        Return the antenna positions of cameras in the reconstruction.

        Parameters
        ----------
        extrinsic : BatchExtrinsic
            Poses of N cameras in model coordinates.
        scale : float
            Meters per model unit, the scale of the georeference.

        Returns
        -------
        Float64Array
            Antenna positions in model coordinates, shape (N, 3).

        Raises
        ------
        ValueError
            If ``scale`` is not positive and finite.
        """
        if not (np.isfinite(scale) and scale > 0.0):
            raise ValueError(f"scale must be positive and finite, got {scale}")
        offsets = np.broadcast_to(self.offset / scale, (len(extrinsic), 1, 3))
        return np.asarray(
            extrinsic.transform_points_to_world(offsets)[:, 0], dtype=np.float64
        )
