from __future__ import annotations

from abc import ABC, abstractmethod

from .alignment_constraints import AlignmentConstraints
from .point_correspondences import PointCorrespondences
from .similarity import Similarity


class SimilaritySolver(ABC):
    """Estimates the similarity transform that best maps source points onto targets."""

    @abstractmethod
    def solve(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> Similarity:
        """
        Estimate the transform from all pairs.

        Parameters
        ----------
        correspondences : PointCorrespondences
            Source points and measured targets with their information.
        constraints : AlignmentConstraints
            Which transforms are allowed.

        Returns
        -------
        Similarity
            The transform from source to target.

        Raises
        ------
        ValueError
            If there are fewer pairs than ``constraints.minimal_sample_size`` or the
            pairs do not determine a transform, such as collinear points under a free
            rotation.
        """
