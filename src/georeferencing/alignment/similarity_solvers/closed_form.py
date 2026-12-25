from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array
from rotation import NearestRotationSolver, RotationMatrices

from ..alignment_constraints import AlignmentConstraints
from ..point_correspondences import PointCorrespondences
from ..rotation_constraint import RotationConstraint
from ..scale_constraint import ScaleConstraint
from ..scale_estimator import ScaleEstimator
from ..similarities import Similarities
from ..similarity import Similarity
from ..similarity_solver import SimilaritySolver

# Spreads below this fraction of the squared magnitudes are rounding noise of centering.
_ROUNDING_SPREAD = (64.0 * float(np.finfo(np.float64).eps)) ** 2


@dataclass(frozen=True)
class ClosedFormSimilaritySolver(SimilaritySolver):
    """
    Weighted closed-form alignment: Umeyama's or Horn's method under constraints.

    Each pair is weighted by the mean of its information over the three axes, so
    the solution is exact for isotropic accuracy and a one-shot approximation
    otherwise. The free rotation comes from Rotation's weighted Wahba solver (SVD for
    Kabsch–Umeyama, quaternion for Horn), the rotation about a vertical axis from the
    angle of the weighted horizontal cross-covariance, and the scale from
    `ScaleEstimator`. Every step is batched, so thousands of minimal samples are
    solved in one call (see `solve_batch`).

    Parameters
    ----------
    scale_estimator : ScaleEstimator, default ScaleEstimator.LEAST_SQUARES
        How a free scale is estimated.
    rotation_solver : NearestRotationSolver, default NearestRotationSolver.SVD
        Decomposition that finds a free rotation.
    degeneracy_tolerance : float, default 1e-10
        Ratio of the second to the largest principal spread of the source or target
        points below which a free rotation is undetermined (collinear points), and
        ratio of horizontal to total spread below which a vertical-axis rotation is.

    Raises
    ------
    ValueError
        If ``degeneracy_tolerance`` is not within [0, 1).
    """

    scale_estimator: ScaleEstimator = ScaleEstimator.LEAST_SQUARES
    rotation_solver: NearestRotationSolver = NearestRotationSolver.SVD
    degeneracy_tolerance: float = 1e-10

    def __post_init__(self) -> None:
        """Validate the tolerance."""
        if not 0.0 <= self.degeneracy_tolerance < 1.0:
            raise ValueError(
                f"degeneracy_tolerance must be within [0, 1), got {self.degeneracy_tolerance}"
            )

    @override
    def solve(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> Similarity:
        """
        Estimate the transform from all pairs in closed form.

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
            If there are too few pairs or they do not determine a transform.
        """
        if correspondences.count < constraints.minimal_sample_size:
            raise ValueError(
                f"at least {constraints.minimal_sample_size} pairs are needed, "
                + f"got {correspondences.count}"
            )
        similarities, is_valid = self.solve_batch(
            correspondences.source[np.newaxis],
            correspondences.target[np.newaxis],
            correspondences.weights[np.newaxis],
            constraints,
        )
        if not bool(is_valid.all()):
            raise ValueError("the pairs do not determine a transform")
        return similarities.similarity(0)

    def solve_batch(
        self,
        source: Float64Array,
        target: Float64Array,
        weights: Float64Array,
        constraints: AlignmentConstraints,
    ) -> tuple[Similarities, BoolArray]:
        """
        Estimate one transform per group of weighted pairs, without validation.

        Parameters
        ----------
        source : Float64Array
            Source points, shape (B, M, 3).
        target : Float64Array
            Target points, shape (B, M, 3).
        weights : Float64Array
            Non-negative weights, shape (B, M).
        constraints : AlignmentConstraints
            Which transforms are allowed.

        Returns
        -------
        tuple[Similarities, BoolArray]
            The transforms, and whether each group determines its transform, shape
            (B,). Transforms of undetermined groups are unspecified but finite.
        """
        total = np.sum(weights, axis=1)
        is_valid = total > 0.0
        normalized = weights / np.where(is_valid, total, 1.0)[:, np.newaxis]
        source_mean = np.sum(normalized[:, :, np.newaxis] * source, axis=1)
        target_mean = np.sum(normalized[:, :, np.newaxis] * target, axis=1)
        source_centered = source - source_mean[:, np.newaxis]
        target_centered = target - target_mean[:, np.newaxis]
        source_spread = np.sum(normalized * np.sum(source_centered**2, axis=2), axis=1)
        target_spread = np.sum(normalized * np.sum(target_centered**2, axis=2), axis=1)
        rotations, is_determined = self._rotations(
            source_centered, target_centered, normalized, is_valid, constraints
        )
        is_valid &= is_determined
        rotated = source_centered @ np.swapaxes(rotations, 1, 2)
        match constraints.scale:
            case ScaleConstraint.FIXED:
                scales = np.full(len(weights), constraints.fixed_scale)
            case ScaleConstraint.FREE:
                magnitude = np.sum(normalized * np.sum(source**2, axis=2), axis=1)
                is_spread = source_spread > _ROUNDING_SPREAD * magnitude
                is_valid &= is_spread
                spread = np.where(is_spread, source_spread, 1.0)
                match self.scale_estimator:
                    case ScaleEstimator.LEAST_SQUARES:
                        correlation = np.sum(
                            normalized * np.sum(rotated * target_centered, axis=2),
                            axis=1,
                        )
                        scales = correlation / spread
                    case ScaleEstimator.SYMMETRIC:
                        scales = np.sqrt(
                            np.where(is_spread, target_spread, 1.0) / spread
                        )
                is_positive = np.isfinite(scales) & (scales > 0.0)
                is_valid &= is_positive
                scales = np.where(is_positive, scales, 1.0)
        translations = target_mean - scales[:, np.newaxis] * (
            rotations @ source_mean[:, :, np.newaxis]
        ).reshape(-1, 3)
        return Similarities(scales, rotations, translations), is_valid

    def _rotations(
        self,
        source: Float64Array,
        target: Float64Array,
        weights: Float64Array,
        is_valid: BoolArray,
        constraints: AlignmentConstraints,
    ) -> tuple[Float64Array, BoolArray]:
        """Return the optimal rotation of each group of centered pairs and its validity."""
        count = len(weights)
        match constraints.rotation:
            case RotationConstraint.FIXED:
                rotations = np.broadcast_to(
                    constraints.fixed_rotation, (count, 3, 3)
                ).copy()
                return rotations, np.ones(count, dtype=np.bool_)
            case RotationConstraint.VERTICAL_AXIS:
                return self._vertical_rotations(
                    source, target, weights, constraints.vertical_axis
                )
            case RotationConstraint.FREE:
                is_determined = self._is_spread_in_plane(source, weights) & (
                    self._is_spread_in_plane(target, weights)
                )
                usable = is_valid & is_determined
                safe_weights = np.where(usable[:, np.newaxis], weights, 1.0)
                aligned = RotationMatrices.align_vectors(
                    source, target, safe_weights, solver=self.rotation_solver
                )
                return np.asarray(aligned.value, dtype=np.float64), is_determined

    def _is_spread_in_plane(
        self, points: Float64Array, weights: Float64Array
    ) -> BoolArray:
        """Whether the centered points of each group span at least a plane."""
        scatter = np.swapaxes(points, 1, 2) @ (weights[:, :, np.newaxis] * points)
        eigenvalues = np.linalg.eigvalsh(scatter)
        return eigenvalues[:, 1] > self.degeneracy_tolerance * eigenvalues[:, 2]

    def _vertical_rotations(
        self,
        source: Float64Array,
        target: Float64Array,
        weights: Float64Array,
        axis: Float64Array,
    ) -> tuple[Float64Array, BoolArray]:
        """Return the optimal rotations about a shared axis and their validity."""
        source_horizontal = source - (source @ axis)[:, :, np.newaxis] * axis
        target_horizontal = target - (target @ axis)[:, :, np.newaxis] * axis
        cosine_sum = np.sum(
            weights * np.sum(source_horizontal * target_horizontal, axis=2), axis=1
        )
        sine_sum = np.sum(
            weights * (np.cross(source_horizontal, target_horizontal) @ axis), axis=1
        )
        is_determined = np.ones(len(weights), dtype=np.bool_)
        for points, horizontal in (
            (source, source_horizontal),
            (target, target_horizontal),
        ):
            spread = np.sum(weights * np.sum(points**2, axis=2), axis=1)
            horizontal_spread = np.sum(weights * np.sum(horizontal**2, axis=2), axis=1)
            is_determined &= horizontal_spread > self.degeneracy_tolerance * spread
        is_determined &= np.hypot(cosine_sum, sine_sum) > 0.0
        angles = np.arctan2(sine_sum, cosine_sum)
        cross = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ]
        )
        sines = np.sin(angles)[:, np.newaxis, np.newaxis]
        versines = (1.0 - np.cos(angles))[:, np.newaxis, np.newaxis]
        rotations = np.eye(3) + sines * cross + versines * (cross @ cross)
        return rotations, is_determined
