from __future__ import annotations

from enum import Enum

from sample_consensus import ResidualCalculator

from .residual_calculators.euclidean import EuclideanResidualCalculator
from .residual_calculators.mahalanobis import MahalanobisResidualCalculator


class ConsensusResidual(Enum):
    """
    How far a pair lies from a candidate transform, for inlier classification.

    Attributes
    ----------
    MAHALANOBIS : ConsensusResidual
        Distance in standard deviations of each target's information. The default:
        one threshold, such as 3, suits pairs of any accuracy and any unit, and a
        missing height counts for nothing.
    EUCLIDEAN : ConsensusResidual
        Distance in target units, such as meters, whatever the accuracy of the
        target.
    """

    MAHALANOBIS = "mahalanobis"
    EUCLIDEAN = "euclidean"

    @property
    def is_scale_free(self) -> bool:
        """
        Whether the threshold is in standard deviations rather than target units.

        Returns
        -------
        bool
            ``True`` only for the Mahalanobis distance.
        """
        match self:
            case ConsensusResidual.MAHALANOBIS:
                return True
            case ConsensusResidual.EUCLIDEAN:
                return False

    def build(self) -> ResidualCalculator:
        """
        Return the residual calculator.

        Returns
        -------
        ResidualCalculator
            The calculator for `CorrespondenceRows`.
        """
        match self:
            case ConsensusResidual.MAHALANOBIS:
                return MahalanobisResidualCalculator()
            case ConsensusResidual.EUCLIDEAN:
                return EuclideanResidualCalculator()
