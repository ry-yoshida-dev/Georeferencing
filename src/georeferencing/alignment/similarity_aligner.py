from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray

from .alignment_constraints import AlignmentConstraints
from .alignment_result import AlignmentResult
from .consensus.robust_alignment_parameters import RobustAlignmentParameters
from .point_correspondences import PointCorrespondences
from .similarity import Similarity
from .similarity_solver import SimilaritySolver
from .similarity_solvers.mahalanobis import MahalanobisSimilaritySolver


@dataclass(frozen=True)
class SimilarityAligner:
    """
    Aligns source points, such as a reconstruction, to measured target positions.

    Parameters
    ----------
    solver : SimilaritySolver, default MahalanobisSimilaritySolver()
        Estimator of the transform; see `SimilarityMethod` for the choices.
    constraints : AlignmentConstraints, default AlignmentConstraints()
        Which transforms are allowed.
    robust : RobustAlignmentParameters | None, default None
        Sample consensus run first to reject wrong pairs, after which ``solver``
        refits the transform to the inliers; ``None`` trusts every pair.
    """

    solver: SimilaritySolver = field(default_factory=MahalanobisSimilaritySolver)
    constraints: AlignmentConstraints = field(default_factory=AlignmentConstraints)
    robust: RobustAlignmentParameters | None = None

    def align(self, correspondences: PointCorrespondences) -> AlignmentResult:
        """
        Fit the transform to the pairs, rejecting wrong ones first when robust.

        Parameters
        ----------
        correspondences : PointCorrespondences
            Source points and measured targets with their information.

        Returns
        -------
        AlignmentResult
            The transform and the error of every pair.

        Raises
        ------
        ValueError
            If the pairs do not determine a transform.
        """
        if self.robust is None:
            is_inlier = np.ones(correspondences.count, dtype=np.bool_)
        else:
            is_inlier = self.robust.run(correspondences, self.constraints).is_inlier
        similarity = self.solver.solve(
            correspondences.subset(is_inlier), self.constraints
        )
        return self.result(similarity, correspondences, is_inlier)

    @staticmethod
    def result(
        similarity: Similarity,
        correspondences: PointCorrespondences,
        is_inlier: BoolArray,
    ) -> AlignmentResult:
        """
        Measure the errors of every pair under a transform.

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
        squared = np.sum(
            errors * (correspondences.information @ errors[:, :, np.newaxis])[:, :, 0],
            axis=1,
        )
        return AlignmentResult(
            similarity=similarity,
            is_inlier=is_inlier,
            errors=errors,
            normalized_errors=np.sqrt(np.maximum(squared, 0.0)),
        )
