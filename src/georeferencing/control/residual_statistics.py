from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array


@dataclass(frozen=True)
class ResidualStatistics:
    """
    Summary of the east, north, and up errors of a set of points.

    Horizontal figures cover every point; vertical and 3D figures cover only the
    points whose height was surveyed, since the height error of a point surveyed
    horizontally only is meaningless. They are NaN when no height was surveyed.

    Parameters
    ----------
    count : int
        Number of points.
    height_count : int
        Number of points with a surveyed height.
    root_mean_square : Float64Array
        Root mean square error east, north, and up in meters, shape (3,).
    horizontal_root_mean_square : float
        Root mean square of the horizontal error length in meters.
    total_root_mean_square : float
        Root mean square of the 3D error length in meters.
    mean : Float64Array
        Mean error east, north, and up in meters, shape (3,): a systematic shift.
    horizontal_maximum : float
        Largest horizontal error length in meters.
    maximum : float
        Largest 3D error length in meters.
    """

    count: int
    height_count: int
    root_mean_square: Float64Array
    horizontal_root_mean_square: float
    total_root_mean_square: float
    mean: Float64Array
    horizontal_maximum: float
    maximum: float

    @classmethod
    def from_errors(
        cls, errors: Float64Array, is_height_measured: BoolArray | None = None
    ) -> ResidualStatistics:
        """
        Summarize errors.

        Parameters
        ----------
        errors : Float64Array
            East, north, and up errors in meters, shape (N, 3) with N >= 1; up
            errors of points without a surveyed height may be anything, NaN
            included.
        is_height_measured : BoolArray | None, default None
            Whether each height was surveyed, shape (N,); ``None`` for all.

        Returns
        -------
        ResidualStatistics
            The summary.

        Raises
        ------
        ValueError
            If ``errors`` is not an (N, 3) array with N >= 1, the mask is
            misshapen, or a used error is not finite.
        """
        if errors.ndim != 2 or errors.shape[1] != 3 or len(errors) == 0:
            raise ValueError(
                f"errors must have shape (N, 3) with N >= 1, got {errors.shape}"
            )
        count = len(errors)
        is_measured = (
            np.ones(count, dtype=np.bool_)
            if is_height_measured is None
            else is_height_measured
        )
        if is_measured.shape != (count,):
            raise ValueError(
                f"is_height_measured must have shape ({count},), got {is_measured.shape}"
            )
        horizontal = errors[:, :2]
        measured = errors[is_measured]
        if not (np.all(np.isfinite(horizontal)) and np.all(np.isfinite(measured))):
            raise ValueError("errors must be finite")
        horizontal_squared = np.mean(horizontal**2, axis=0)
        height_count = len(measured)
        if height_count > 0:
            vertical_squared = float(np.mean(measured[:, 2] ** 2))
            vertical_mean = float(np.mean(measured[:, 2]))
            total_squared = float(np.mean(np.sum(measured**2, axis=1)))
            maximum = float(np.max(np.linalg.norm(measured, axis=1)))
        else:
            vertical_squared = vertical_mean = total_squared = maximum = math.nan
        return cls(
            count=count,
            height_count=height_count,
            root_mean_square=np.sqrt(np.append(horizontal_squared, vertical_squared)),
            horizontal_root_mean_square=math.sqrt(float(np.sum(horizontal_squared))),
            total_root_mean_square=math.sqrt(total_squared),
            mean=np.append(np.mean(horizontal, axis=0), vertical_mean),
            horizontal_maximum=float(np.max(np.linalg.norm(horizontal, axis=1))),
            maximum=maximum,
        )
