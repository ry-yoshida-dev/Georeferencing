from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array

from .constraints import AlignmentConstraints
from .point_correspondences import PointCorrespondences
from .similarity import Similarity
from .similarity_linearization import SimilarityLinearization

# Eigenvalues below this fraction of the largest are rounding noise of rotation.
_RANK_TOLERANCE = 1e-12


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
    observation_count : int
        Number of independent observations of the inliers: the rank of each
        information matrix summed, so a fix without a height counts two.
    degrees_of_freedom : int
        Number of estimated parameters P.
    covariance : Float64Array | None
        Covariance of the free parameters implied by the information alone, shape
        (P, P), in the order of `SimilarityLinearization`: rotation increment on
        the left, logarithmic scale, translation. ``None`` when the information
        does not determine them. Multiply by `variance_factor` for the covariance
        that the residuals support.
    """

    similarity: Similarity
    is_inlier: BoolArray
    errors: Float64Array
    normalized_errors: Float64Array
    observation_count: int
    degrees_of_freedom: int
    covariance: Float64Array | None

    @classmethod
    def from_fit(
        cls,
        similarity: Similarity,
        correspondences: PointCorrespondences,
        is_inlier: BoolArray,
        constraints: AlignmentConstraints,
    ) -> AlignmentResult:
        """
        Measure the errors of every pair and the precision of a fitted transform.

        Parameters
        ----------
        similarity : Similarity
            The transform from source to target.
        correspondences : PointCorrespondences
            The pairs.
        is_inlier : BoolArray
            Whether each pair was used for the fit, shape (N,).
        constraints : AlignmentConstraints
            Which parameters were estimated.

        Returns
        -------
        AlignmentResult
            The transform, the error of every pair, and the precision.
        """
        errors = similarity.apply(correspondences.source) - correspondences.target
        inliers = correspondences.subset(is_inlier)
        linearization = SimilarityLinearization.at(
            inliers.source,
            inliers.target,
            inliers.information,
            similarity.rotation,
            similarity.scale,
            similarity.translation,
            constraints,
        )
        return cls(
            similarity=similarity,
            is_inlier=is_inlier,
            errors=errors,
            normalized_errors=np.sqrt(correspondences.squared_mahalanobis(errors)),
            observation_count=cls._observation_count(inliers.information),
            degrees_of_freedom=constraints.degrees_of_freedom,
            covariance=linearization.covariance(),
        )

    @property
    def redundancy(self) -> int:
        """
        Return the number of observations beyond those the parameters need.

        Returns
        -------
        int
            ``observation_count`` minus the number of free parameters.
        """
        return self.observation_count - self.degrees_of_freedom

    @property
    def variance_factor(self) -> float:
        """
        Return the a posteriori variance factor of the fit.

        Near 1 when the stated accuracy of the targets matches the residuals;
        above 1 when they were optimistic.

        Returns
        -------
        float
            Sum of the squared normalized errors of the inliers over the
            redundancy, NaN without redundancy.
        """
        if self.redundancy <= 0:
            return math.nan
        squared = self.normalized_errors**2 @ self.is_inlier.astype(np.float64)
        return float(squared) / self.redundancy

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

    @staticmethod
    def _observation_count(information: Float64Array) -> int:
        """Return the summed rank of information matrices."""
        eigenvalues = np.linalg.eigvalsh(information)
        is_observed = np.greater(
            eigenvalues, _RANK_TOLERANCE * eigenvalues[:, -1:]
        ) & np.greater(eigenvalues, 0.0)
        return int(np.count_nonzero(is_observed))
