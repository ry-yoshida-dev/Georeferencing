from __future__ import annotations

from enum import Enum
from typing import Final

import numpy as np
from array_type import Float64Array

# Camera axes of the reconstruction (x right, y down, z forward) as photogrammetric
# image axes (x right, y up, z backward).
_PHOTOGRAMMETRIC: Final = np.diag([1.0, -1.0, -1.0])
# Body axes of a gimbal (x forward, y right, z down) in camera axes.
_BODY: Final = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
# North, east, down in east, north, up.
_NORTH_EAST_DOWN: Final = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# Cosine of the middle angle below which the other two turn about one axis, so that
# rounding of the rotation would decide how they share the turn.
_GIMBAL_LOCK: Final = 1e-9


class CameraAngleConvention(Enum):
    """
    Angles that describe the attitude of a camera in east-north-up axes.

    Attributes
    ----------
    OMEGA_PHI_KAPPA
        Photogrammetric angles with ``R = Rx(omega) Ry(phi) Rz(kappa)`` turning image
        axes (x right, y up, z backward) into east, north, and up, as Pix4D and
        Metashape export them; a nadir image with its top to the north has all
        three zero. At a phi of ±90, an optical axis along west or east, omega is
        set to zero and kappa alone turns the image.
    YAW_PITCH_ROLL
        Gimbal angles with ``R = Rz(yaw) Ry(pitch) Rx(roll)`` turning body axes (x
        along the optical axis, y to the right of the image, z to its bottom) into
        north, east, and down, as DJI records them: the yaw is the heading of the
        optical axis clockwise from north, the pitch its elevation, -90 at nadir.
        At nadir and zenith the roll is set to zero and the yaw alone turns the
        image; at nadir its top then points to the yaw.
    """

    OMEGA_PHI_KAPPA = "omega_phi_kappa"
    YAW_PITCH_ROLL = "yaw_pitch_roll"

    def angles(self, rotations: Float64Array) -> Float64Array:
        """
        Return the angles of camera attitudes.

        Parameters
        ----------
        rotations : Float64Array
            Rotations from camera axes (x right, y down, z forward) to east, north,
            and up, shape (N, 3, 3).

        Returns
        -------
        Float64Array
            The three angles of the convention in its order, in degrees, shape
            (N, 3).

        Raises
        ------
        ValueError
            If ``rotations`` is not of shape (N, 3, 3).
        """
        if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
            raise ValueError(
                f"rotations must have shape (N, 3, 3), got {rotations.shape}"
            )
        match self:
            case CameraAngleConvention.OMEGA_PHI_KAPPA:
                matrices = rotations @ _PHOTOGRAMMETRIC
                cosine = np.hypot(matrices[:, 0, 0], matrices[:, 0, 1])
                phi = np.arctan2(matrices[:, 0, 2], cosine)
                is_locked = cosine < _GIMBAL_LOCK
                omega = np.where(
                    is_locked, 0.0, np.arctan2(-matrices[:, 1, 2], matrices[:, 2, 2])
                )
                kappa = np.where(
                    is_locked,
                    np.arctan2(matrices[:, 1, 0], matrices[:, 1, 1]),
                    np.arctan2(-matrices[:, 0, 1], matrices[:, 0, 0]),
                )
                return np.degrees(np.column_stack([omega, phi, kappa]))
            case CameraAngleConvention.YAW_PITCH_ROLL:
                matrices = _NORTH_EAST_DOWN @ rotations @ _BODY
                cosine = np.hypot(matrices[:, 0, 0], matrices[:, 1, 0])
                pitch = np.arctan2(-matrices[:, 2, 0], cosine)
                is_locked = cosine < _GIMBAL_LOCK
                yaw = np.where(
                    is_locked,
                    np.arctan2(-matrices[:, 0, 1], matrices[:, 1, 1]),
                    np.arctan2(matrices[:, 1, 0], matrices[:, 0, 0]),
                )
                roll = np.where(
                    is_locked, 0.0, np.arctan2(matrices[:, 2, 1], matrices[:, 2, 2])
                )
                return np.degrees(np.column_stack([yaw, pitch, roll]))
