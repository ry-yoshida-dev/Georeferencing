from __future__ import annotations

from enum import Enum

from sample_consensus import (
    EvaluatorConfig,
    LmedsEvaluatorConfig,
    MagsacEvaluatorConfig,
    MsacEvaluatorConfig,
    RansacEvaluatorConfig,
)


class ConsensusEvaluator(Enum):
    """
    How sample consensus scores a candidate transform.

    Attributes
    ----------
    MAGSAC_PLUS_PLUS : ConsensusEvaluator
        MAGSAC++ (Barath et al., 2020): marginalizes the inlier threshold over a range
        of noise scales, so the result depends little on the exact threshold. The
        default.
    MSAC : ConsensusEvaluator
        Truncated quadratic loss: inliers count by their residual, outliers by the
        threshold.
    RANSAC : ConsensusEvaluator
        Inlier count, ties broken arbitrarily.
    LMEDS : ConsensusEvaluator
        Least median of squares: needs no threshold, but fails beyond 50 % outliers.
    """

    MAGSAC_PLUS_PLUS = "magsac_plus_plus"
    MSAC = "msac"
    RANSAC = "ransac"
    LMEDS = "lmeds"

    @property
    def is_threshold_used(self) -> bool:
        """
        Whether the evaluator classifies pairs by the threshold.

        Returns
        -------
        bool
            ``False`` only for LMedS.
        """
        match self:
            case (
                ConsensusEvaluator.MAGSAC_PLUS_PLUS
                | ConsensusEvaluator.MSAC
                | ConsensusEvaluator.RANSAC
            ):
                return True
            case ConsensusEvaluator.LMEDS:
                return False

    def build(self, threshold: float) -> EvaluatorConfig:
        """
        Return the SampleConsensus configuration of the evaluator.

        Parameters
        ----------
        threshold : float
            Largest residual of an inlier, unused by LMedS.

        Returns
        -------
        EvaluatorConfig
            The configuration.
        """
        match self:
            case ConsensusEvaluator.MAGSAC_PLUS_PLUS:
                return MagsacEvaluatorConfig(threshold=threshold)
            case ConsensusEvaluator.MSAC:
                return MsacEvaluatorConfig(threshold=threshold)
            case ConsensusEvaluator.RANSAC:
                return RansacEvaluatorConfig(threshold=threshold)
            case ConsensusEvaluator.LMEDS:
                return LmedsEvaluatorConfig()
