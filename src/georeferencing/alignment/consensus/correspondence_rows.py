from __future__ import annotations

from typing import Final

import numpy as np
from array_type import Float64Array

from ..point_correspondences import PointCorrespondences


class CorrespondenceRows:
    """
    Layout of point pairs as the data rows of sample consensus.

    Each row holds the source point, the target point, the whitening matrix ``W``
    of the target (row-major, with ``Wᵀ W`` its information), and its scalar weight,
    16 columns in all, so that the solver and the residual calculators read the same
    columns.
    """

    DIMENSION: Final[int] = 16

    @classmethod
    def pack(cls, correspondences: PointCorrespondences) -> Float64Array:
        """
        Lay out pairs as rows.

        Parameters
        ----------
        correspondences : PointCorrespondences
            The pairs.

        Returns
        -------
        Float64Array
            Rows with shape (N, 16).
        """
        eigenvalues, eigenvectors = np.linalg.eigh(correspondences.information)
        roots = np.sqrt(np.maximum(eigenvalues, 0.0))
        whitening = roots[:, :, np.newaxis] * np.swapaxes(eigenvectors, 1, 2)
        return np.concatenate(
            [
                correspondences.source,
                correspondences.target,
                whitening.reshape(-1, 9),
                correspondences.weights[:, np.newaxis],
            ],
            axis=1,
        )

    @staticmethod
    def source(rows: Float64Array) -> Float64Array:
        """
        Return the source points of rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 16).

        Returns
        -------
        Float64Array
            Source points, shape (..., 3).
        """
        return rows[..., 0:3]

    @staticmethod
    def target(rows: Float64Array) -> Float64Array:
        """
        Return the target points of rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 16).

        Returns
        -------
        Float64Array
            Target points, shape (..., 3).
        """
        return rows[..., 3:6]

    @staticmethod
    def whitening(rows: Float64Array) -> Float64Array:
        """
        Return the whitening matrices of rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (N, 16).

        Returns
        -------
        Float64Array
            Matrices ``W`` with ``Wᵀ W`` the information, shape (N, 3, 3).
        """
        return rows[:, 6:15].reshape(-1, 3, 3)

    @staticmethod
    def weights(rows: Float64Array) -> Float64Array:
        """
        Return the scalar weights of rows.

        Parameters
        ----------
        rows : Float64Array
            Rows with shape (..., 16).

        Returns
        -------
        Float64Array
            Mean information over the three axes, shape (...,).
        """
        return rows[..., 15]
