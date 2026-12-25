from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from sample_consensus import SACRunner, TerminationCriterion

from ..constraints import AlignmentConstraints
from ..point_correspondences import PointCorrespondences
from ..similarity import Similarity
from ..similarity_solvers.closed_form import ClosedFormSimilaritySolver
from .evaluator import ConsensusEvaluator
from .residual import ConsensusResidual
from .sampling import ConsensusSampling
from .similarity_solver import SimilarityConsensusSolver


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
        residual, target units for the Euclidean one. Three standard deviations
        keep 99.73 % of a 1D Gaussian error but only about 97.1 % of a 3D one,
        since the squared Mahalanobis length of a 3D error follows χ² with three
        degrees of freedom (P(χ²₃ ≤ 9) ≈ 0.971).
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

    def build_runner(
        self, weights: Float64Array, constraints: AlignmentConstraints
    ) -> SACRunner[PointCorrespondences, Similarity]:
        """
        Assemble the sample consensus for pairs of given weights.

        Parameters
        ----------
        weights : Float64Array
            Scalar weight of each pair, shape (N,); PROSAC samples the heaviest
            pairs first.
        constraints : AlignmentConstraints
            Which transforms are allowed.

        Returns
        -------
        SACRunner[PointCorrespondences, Similarity]
            The runner; its ``try_run`` returns ``None`` when no sample determines a
            transform.
        """
        return SACRunner(
            solver=SimilarityConsensusSolver(constraints, self.closed_form),
            residual_calculator=self.residual.build(),
            evaluator_config=self.evaluator.build(self.threshold),
            sampler=self.sampling.build(weights),
            termination=self.termination,
            seed=self.seed,
        )
