from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from .point_correspondences import PointCorrespondences
from .similarity import Similarity


@dataclass(frozen=True, eq=False)
class AlignmentResult:
    """
    A fitted similarity transform and how well each pair agrees with it.

    Parameters
    ----------
    similarity : Similarity
        The transform from source to target.
    is_inlier : BoolArray
        Whether each pair was used for the fit, shape (N,).
    errors : Float64Array
        Transformed source minus target of each pair, shape (N, 3).
    normalized_errors : Float64Array
        Mahalanobis length of each error under its target's information, shape (N,).
    """

    similarity: Similarity
    is_inlier: BoolArray
    errors: Float64Array
    normalized_errors: Float64Array

    @classmethod
    def from_fit(
        cls,
        similarity: Similarity,
        correspondences: PointCorrespondences,
        is_inlier: BoolArray,
    ) -> AlignmentResult:
        """
        Measure the errors of every pair under a fitted transform.

        Parameters
        ----------
        similarity : Similarity
            The transform from source to target.
        correspondences : PointCorrespondences
            The pairs.
        is_inlier : BoolArray
            Whether each pair was used for the fit, shape (N,).

        Returns
        -------
        AlignmentResult
            The transform and the error of every pair.
        """
        errors = similarity.apply(correspondences.source) - correspondences.target
        return cls(
            similarity=similarity,
            is_inlier=is_inlier,
            errors=errors,
            normalized_errors=np.sqrt(correspondences.squared_mahalanobis(errors)),
        )

    @property
    def inlier_count(self) -> int:
        """
        Return the number of pairs used for the fit.

        Returns
        -------
        int
            Count of ``True`` in ``is_inlier``.
        """
        return int(np.count_nonzero(self.is_inlier))

    @property
    def root_mean_square_error(self) -> float:
        """
        Return the root mean square length of the errors of the inliers.

        Returns
        -------
        float
            The error in target units.
        """
        squared = np.sum(self.errors**2, axis=1) @ self.is_inlier.astype(np.float64)
        return float(np.sqrt(squared / self.inlier_count))
