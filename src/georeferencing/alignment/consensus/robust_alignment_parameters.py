from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sample_consensus import ConsensusResult, SACRunner, TerminationCriterion

from ..alignment_constraints import AlignmentConstraints
from ..point_correspondences import PointCorrespondences
from ..similarity import Similarity
from ..similarity_solvers.closed_form import ClosedFormSimilaritySolver
from .consensus_evaluator import ConsensusEvaluator
from .consensus_residual import ConsensusResidual
from .consensus_sampling import ConsensusSampling
from .similarity_consensus_solver import SimilarityConsensusSolver


def _termination() -> TerminationCriterion:
    """Return a strict termination for the few pairs of georeferencing."""
    return TerminationCriterion(confidence=0.9999, max_iterations=10_000)


@dataclass(frozen=True)
class RobustAlignmentParameters:
    """
    Settings of the sample consensus that separates wrong pairs from right ones.

    Wrong GPS fixes, mismatched control points, and misplaced image observations are
    gross errors that least squares cannot absorb; sample consensus finds the
    transform most pairs agree on first.

    Parameters
    ----------
    evaluator : ConsensusEvaluator, default ConsensusEvaluator.MAGSAC_PLUS_PLUS
        How a candidate transform is scored.
    residual : ConsensusResidual, default ConsensusResidual.MAHALANOBIS
        How far a pair lies from a candidate.
    threshold : float, default 3.0
        Largest residual of an inlier: standard deviations for the Mahalanobis
        residual (3 is the 99 % quantile of nothing but a 1D error and keeps about
        97 % of 3D Gaussian inliers), target units for the Euclidean one.
    sampling : ConsensusSampling, default ConsensusSampling.UNIFORM
        Which pairs form the minimal samples.
    termination : TerminationCriterion, default confidence 0.9999, 10,000 iterations
        When sampling stops.
    closed_form : ClosedFormSimilaritySolver, default ClosedFormSimilaritySolver()
        Solver of the minimal samples and weighted refits.
    seed : int | None, default 0
        Seed of the sampling; ``None`` for a fresh one each run.

    Raises
    ------
    ValueError
        If ``threshold`` is not positive and finite.
    """

    evaluator: ConsensusEvaluator = ConsensusEvaluator.MAGSAC_PLUS_PLUS
    residual: ConsensusResidual = ConsensusResidual.MAHALANOBIS
    threshold: float = 3.0
    sampling: ConsensusSampling = ConsensusSampling.UNIFORM
    termination: TerminationCriterion = field(default_factory=_termination)
    closed_form: ClosedFormSimilaritySolver = field(
        default_factory=ClosedFormSimilaritySolver
    )
    seed: int | None = 0

    def __post_init__(self) -> None:
        """Validate the threshold."""
        if not (np.isfinite(self.threshold) and self.threshold > 0.0):
            raise ValueError(
                f"threshold must be positive and finite, got {self.threshold}"
            )

    def run(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> ConsensusResult[Similarity]:
        """
        Find the transform most pairs agree on.

        Parameters
        ----------
        correspondences : PointCorrespondences
            The pairs, some possibly wrong.
        constraints : AlignmentConstraints
            Which transforms are allowed.

        Returns
        -------
        ConsensusResult[Similarity]
            The transform and its inliers.

        Raises
        ------
        ValueError
            If there are fewer pairs than a minimal sample, or no sample determines a
            transform.
        """
        if correspondences.count < constraints.minimal_sample_size:
            raise ValueError(
                f"at least {constraints.minimal_sample_size} pairs are needed, "
                + f"got {correspondences.count}"
            )
        runner = SACRunner(
            solver=SimilarityConsensusSolver(constraints, self.closed_form),
            residual_calculator=self.residual.build(),
            evaluator_config=self.evaluator.build(self.threshold),
            sampler=self.sampling.build(correspondences.weights),
            termination=self.termination,
            seed=self.seed,
        )
        result = runner.try_run(correspondences)
        if result is None:
            raise ValueError("no sample of the pairs determines a transform")
        return result
