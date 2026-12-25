from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IndexArray


@dataclass(frozen=True, eq=False)
class ControlPointObservations:
    """
    Where control and check points were marked in images.

    Parameters
    ----------
    image_indices : IndexArray
        Image of each observation, shape (O,).
    point_indices : IndexArray
        Point of each observation, shape (O,).
    pixels : Float64Array
        Marked pixel of each observation, shape (O, 2), in the pixel convention of
        the cameras.

    Raises
    ------
    ValueError
        If the shapes disagree, an index is negative, or a pixel is not finite.
    """

    image_indices: IndexArray
    point_indices: IndexArray
    pixels: Float64Array

    def __post_init__(self) -> None:
        """Validate the shapes and values."""
        count = len(self.pixels)
        if self.pixels.shape != (count, 2) or not np.all(np.isfinite(self.pixels)):
            raise ValueError(
                f"pixels must be a finite (O, 2) array, got shape {self.pixels.shape}"
            )
        if self.image_indices.shape != (count,) or self.point_indices.shape != (count,):
            raise ValueError(
                f"image_indices and point_indices must have shape ({count},), got "
                + f"{self.image_indices.shape} and {self.point_indices.shape}"
            )
        if np.any(self.image_indices < 0) or np.any(self.point_indices < 0):
            raise ValueError("indices must not be negative")

    @property
    def count(self) -> int:
        """
        Return the number of observations.

        Returns
        -------
        int
            O.
        """
        return len(self.pixels)
