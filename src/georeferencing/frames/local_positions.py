from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, Float64Array, IndexArray
from multi_view_geometry import PointCorrespondences


@dataclass(frozen=True, eq=False)
class LocalPositions:
    """
    Measured positions in a local tangent plane, with the information of each measurement.

    Information matrices, the inverses of covariances, express accuracy here because
    they stay finite when a direction is not measured at all: a GPS fix without
    altitude has zero information along the vertical.

    Parameters
    ----------
    positions : Float64Array
        Positions in meters, shape (N, 3).
    information : Float64Array
        Symmetric positive semi-definite information matrices in 1/m², shape
        (N, 3, 3).

    Raises
    ------
    ValueError
        If the shapes disagree, a value is not finite, or an information matrix is not
        symmetric positive semi-definite.
    """

    positions: Float64Array
    information: Float64Array

    def __post_init__(self) -> None:
        """Validate the shapes and the information matrices."""
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError(
                f"positions must have shape (N, 3), got {self.positions.shape}"
            )
        if self.information.shape != (len(self.positions), 3, 3):
            raise ValueError(
                f"information must have shape ({len(self.positions)}, 3, 3), "
                + f"got {self.information.shape}"
            )
        if not (
            np.all(np.isfinite(self.positions))
            and np.all(np.isfinite(self.information))
        ):
            raise ValueError("positions and information must be finite")
        if not np.allclose(
            self.information, np.swapaxes(self.information, 1, 2), rtol=1e-9, atol=0.0
        ):
            raise ValueError("information matrices must be symmetric")
        if len(self.information) > 0:
            eigenvalues = np.linalg.eigvalsh(self.information)
            scale = np.max(np.abs(eigenvalues), axis=1)
            if np.any(eigenvalues[:, 0] < -1e-12 * scale):
                raise ValueError("information matrices must be positive semi-definite")

    @property
    def count(self) -> int:
        """
        Return the number of positions.

        Returns
        -------
        int
            N.
        """
        return len(self.positions)

    def subset(self, indices: IndexArray | BoolArray) -> LocalPositions:
        """
        Return the positions at some indices.

        Parameters
        ----------
        indices : IndexArray | BoolArray
            Indices or a boolean mask into the positions.

        Returns
        -------
        LocalPositions
            The selected positions with their information.
        """
        return LocalPositions(
            positions=self.positions[indices], information=self.information[indices]
        )

    def paired_with(self, source: npt.ArrayLike) -> PointCorrespondences:
        """
        Pair points of a reconstruction with these positions as their targets.

        Parameters
        ----------
        source : array_like
            Points of the reconstruction, one per position, shape (N, 3).

        Returns
        -------
        PointCorrespondences
            Pairs whose targets carry the information of the positions.

        Raises
        ------
        ValueError
            If ``source`` is not a finite array of shape (N, 3).
        """
        return PointCorrespondences(
            np.asarray(source, dtype=np.float64), self.positions, self.information
        )
