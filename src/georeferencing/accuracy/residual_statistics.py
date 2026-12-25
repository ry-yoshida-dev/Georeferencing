from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from array_type import BoolArray, Float64Array

# Quantiles of the circular normal distribution at 95 and 90 percent, per standard
# deviation of one horizontal component, and of the normal distribution.
_CIRCULAR_95: Final = 2.4477
_CIRCULAR_90: Final = 2.1460
_LINEAR_95: Final = 1.9600
_LINEAR_90: Final = 1.6449
# Smallest ratio of the east and north errors for which NSSDA admits a circular
# distribution.
_CIRCULAR_RATIO: Final = 0.6


@dataclass(frozen=True)
class ResidualStatistics:
    """
    Summary of the east, north, and up errors of a set of points.

    Horizontal figures cover the points whose horizontal position was surveyed,
    vertical figures those whose height was surveyed, and 3D figures those with
    both, since an error in a component that was not surveyed is meaningless. A
    figure is NaN when no point qualifies for it.

    The accuracy figures at 95 and 90 percent follow the National Standard for
    Spatial Data Accuracy (NSSDA) and the ASPRS standards: they assume unbiased,
    normally distributed errors, which check points, not control points, attest.

    Parameters
    ----------
    count : int
        Number of points.
    horizontal_count : int
        Number of points with a surveyed horizontal position.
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
    horizontal_count: int
    height_count: int
    root_mean_square: Float64Array
    horizontal_root_mean_square: float
    total_root_mean_square: float
    mean: Float64Array
    horizontal_maximum: float
    maximum: float

    @property
    def horizontal_accuracy_95(self) -> float:
        """
        Return the horizontal accuracy at 95 percent confidence, as NSSDA reports it.

        Returns
        -------
        float
            ``2.4477`` times the mean of the east and north root mean square errors
            in meters, ``1.7308`` times the horizontal one when they are equal; NaN
            when the smaller is below 0.6 of the larger, where NSSDA admits no
            circular distribution.
        """
        return _CIRCULAR_95 * self._circular_sigma()

    @property
    def circular_error_90(self) -> float:
        """
        Return the circular error at 90 percent, CE90.

        Returns
        -------
        float
            ``2.1460`` times the mean of the east and north root mean square errors
            in meters, under the same condition as `horizontal_accuracy_95`.
        """
        return _CIRCULAR_90 * self._circular_sigma()

    @property
    def vertical_accuracy_95(self) -> float:
        """
        Return the vertical accuracy at 95 percent confidence, as NSSDA reports it.

        Returns
        -------
        float
            ``1.9600`` times the root mean square error up in meters.
        """
        return _LINEAR_95 * self._root_mean_square(2)

    @property
    def linear_error_90(self) -> float:
        """
        Return the linear error at 90 percent, LE90.

        Returns
        -------
        float
            ``1.6449`` times the root mean square error up in meters.
        """
        return _LINEAR_90 * self._root_mean_square(2)

    def _root_mean_square(self, axis: int) -> float:
        """Return the root mean square error along one axis."""
        return float(self.root_mean_square[axis : axis + 1].reshape(()))

    def _circular_sigma(self) -> float:
        """Return the standard deviation of a circular horizontal error, or NaN."""
        east, north = self._root_mean_square(0), self._root_mean_square(1)
        larger = max(east, north)
        if not larger > 0.0:
            return larger
        if min(east, north) < _CIRCULAR_RATIO * larger:
            return math.nan
        return 0.5 * (east + north)

    @classmethod
    def from_errors(
        cls,
        errors: Float64Array,
        is_height_measured: BoolArray | None = None,
        is_horizontal_measured: BoolArray | None = None,
    ) -> ResidualStatistics:
        """
        Summarize errors.

        Parameters
        ----------
        errors : Float64Array
            East, north, and up errors in meters, shape (N, 3) with N >= 1; errors
            in components that were not surveyed may be anything, NaN included.
        is_height_measured : BoolArray | None, default None
            Whether each height was surveyed, shape (N,); ``None`` for all.
        is_horizontal_measured : BoolArray | None, default None
            Whether each horizontal position was surveyed, shape (N,); ``None`` for
            all.

        Returns
        -------
        ResidualStatistics
            The summary.

        Raises
        ------
        ValueError
            If ``errors`` is not an (N, 3) array with N >= 1, a mask is misshapen,
            or a used error is not finite.
        """
        if errors.ndim != 2 or errors.shape[1] != 3 or len(errors) == 0:
            raise ValueError(
                f"errors must have shape (N, 3) with N >= 1, got {errors.shape}"
            )
        count = len(errors)
        is_height = cls._mask(is_height_measured, count, "is_height_measured")
        is_horizontal = cls._mask(
            is_horizontal_measured, count, "is_horizontal_measured"
        )
        horizontal = errors[is_horizontal, :2]
        vertical = errors[is_height, 2]
        full = errors[is_horizontal & is_height]
        if not (np.all(np.isfinite(horizontal)) and np.all(np.isfinite(vertical))):
            raise ValueError("errors must be finite")
        horizontal_squared = cls._mean(horizontal**2)
        horizontal_lengths = np.linalg.norm(horizontal, axis=1)
        full_lengths = np.linalg.norm(full, axis=1)
        return cls(
            count=count,
            horizontal_count=len(horizontal),
            height_count=len(vertical),
            root_mean_square=np.sqrt(
                np.append(horizontal_squared, cls._mean(vertical**2))
            ),
            horizontal_root_mean_square=math.sqrt(float(np.sum(horizontal_squared))),
            total_root_mean_square=math.sqrt(float(cls._mean(full_lengths**2))),
            mean=np.append(cls._mean(horizontal), cls._mean(vertical)),
            horizontal_maximum=cls._maximum(horizontal_lengths),
            maximum=cls._maximum(full_lengths),
        )

    @staticmethod
    def _mask(mask: BoolArray | None, count: int, name: str) -> BoolArray:
        """Return a validated mask, all true when absent."""
        if mask is None:
            return np.ones(count, dtype=np.bool_)
        if mask.shape != (count,):
            raise ValueError(f"{name} must have shape ({count},), got {mask.shape}")
        return mask

    @staticmethod
    def _mean(values: Float64Array) -> Float64Array:
        """Return the mean over the first axis, NaN when there is no row."""
        if len(values) == 0:
            return np.full(values.shape[1:], np.nan)
        return np.mean(values, axis=0)

    @staticmethod
    def _maximum(values: Float64Array) -> float:
        """Return the largest value, NaN when there is none."""
        if len(values) == 0:
            return math.nan
        return float(np.max(values))
