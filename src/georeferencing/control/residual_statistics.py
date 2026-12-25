from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True)
class ResidualStatistics:
    """
    Summary of the east, north, and up errors of a set of points.

    Parameters
    ----------
    count : int
        Number of points.
    root_mean_square : Float64Array
        Root mean square error east, north, and up in meters, shape (3,).
    horizontal_root_mean_square : float
        Root mean square of the horizontal error length in meters.
    total_root_mean_square : float
        Root mean square of the 3D error length in meters.
    mean : Float64Array
        Mean error east, north, and up in meters, shape (3,): a systematic shift.
    maximum : float
        Largest 3D error length in meters.
    """

    count: int
    root_mean_square: Float64Array
    horizontal_root_mean_square: float
    total_root_mean_square: float
    mean: Float64Array
    maximum: float

    @classmethod
    def from_errors(cls, errors: Float64Array) -> ResidualStatistics:
        """
        Summarize errors.

        Parameters
        ----------
        errors : Float64Array
            East, north, and up errors in meters, shape (N, 3) with N >= 1.

        Returns
        -------
        ResidualStatistics
            The summary.

        Raises
        ------
        ValueError
            If ``errors`` is not a finite (N, 3) array with N >= 1.
        """
        if errors.ndim != 2 or errors.shape[1] != 3 or len(errors) == 0:
            raise ValueError(
                f"errors must have shape (N, 3) with N >= 1, got {errors.shape}"
            )
        if not np.all(np.isfinite(errors)):
            raise ValueError("errors must be finite")
        squared = np.mean(errors**2, axis=0)
        return cls(
            count=len(errors),
            root_mean_square=np.sqrt(squared),
            horizontal_root_mean_square=math.sqrt(float(np.sum(squared[:2]))),
            total_root_mean_square=math.sqrt(float(np.sum(squared))),
            mean=np.mean(errors, axis=0),
            maximum=float(np.max(np.linalg.norm(errors, axis=1))),
        )
