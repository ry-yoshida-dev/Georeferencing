from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np
from array_type import Float64Array
from rotation import RotationMatrix, RotationVector

from ..constraints import AlignmentConstraints
from ..point_correspondences import PointCorrespondences
from ..rotation_constraint import RotationConstraint
from ..scale_constraint import ScaleConstraint
from ..similarity import Similarity
from ..similarity_solver import SimilaritySolver
from .closed_form import ClosedFormSimilaritySolver

_MAXIMUM_HALVINGS = 30
# Relative cost increase accepted as rounding at convergence.
_COST_ROUNDING = 1e-15


@dataclass(frozen=True)
class MahalanobisSimilaritySolver(SimilaritySolver):
    """
    Maximum-likelihood alignment under the full covariance of every target.

    It minimizes the sum of squared Mahalanobis distances
    ``Σ eᵢᵀ Ωᵢ eᵢ`` with ``eᵢ = s R xᵢ + t − yᵢ``, the maximum-likelihood transform
    when each target is Gaussian with information ``Ωᵢ``: a GPS height half as
    accurate as its position, or a fix without height, pulls the solution only as
    much as it deserves. No closed form exists for anisotropic weights, so
    Gauss-Newton refines the closed-form solution with analytic Jacobians, the
    rotation updated on the manifold (``R ← exp(δ) R``) and the scale in logarithm
    (``s ← s·exp(σ)``) so it stays positive; points are centered first, so
    Earth-centred coordinates lose no precision. A step that would raise the cost
    is halved, and iteration stops once the full step is below the tolerance. For
    isotropic information it returns the closed-form solution.

    Parameters
    ----------
    initializer : ClosedFormSimilaritySolver, default ClosedFormSimilaritySolver()
        Closed-form solver of the starting transform.
    max_iterations : int, default 50
        Largest number of Gauss-Newton steps.
    step_tolerance : float, default 1e-12
        Convergence threshold on the rotation and log-scale steps, and on the
        translation step relative to the spread of the targets.
    condition_limit : float, default 1e12
        Largest condition number of the normal matrix after Jacobi equilibration,
        which removes the disparity of units between rotation, scale, and
        translation; above it the information does not determine the transform.

    Raises
    ------
    ValueError
        If ``max_iterations`` is negative, ``step_tolerance`` is not positive, or
        ``condition_limit`` is not greater than 1.
    """

    initializer: ClosedFormSimilaritySolver = field(
        default_factory=ClosedFormSimilaritySolver
    )
    max_iterations: int = 50
    step_tolerance: float = 1e-12
    condition_limit: float = 1e12

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.max_iterations < 0:
            raise ValueError(
                f"max_iterations must not be negative, got {self.max_iterations}"
            )
        if not self.step_tolerance > 0.0:
            raise ValueError(
                f"step_tolerance must be positive, got {self.step_tolerance}"
            )
        if not (np.isfinite(self.condition_limit) and self.condition_limit > 1.0):
            raise ValueError(
                f"condition_limit must be finite and greater than 1, got {self.condition_limit}"
            )

    @override
    def solve(
        self, correspondences: PointCorrespondences, constraints: AlignmentConstraints
    ) -> Similarity:
        """
        Estimate the maximum-likelihood transform.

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
            If there are too few pairs, they do not determine a transform, or their
            information leaves a direction of the transform undetermined.
        """
        initial = self.initializer.solve(correspondences, constraints)
        weights = correspondences.weights / np.sum(correspondences.weights)
        source_mean = weights @ correspondences.source
        target_mean = weights @ correspondences.target
        source = correspondences.source - source_mean
        target = correspondences.target - target_mean
        rotation = initial.rotation.copy()
        scale = initial.scale
        offset = initial.apply(source_mean) - target_mean
        target_size = float(np.sqrt(weights @ np.sum(target**2, axis=1))) + 1.0
        cost = self._cost(correspondences, source, target, rotation, scale, offset)
        for _ in range(self.max_iterations):
            jacobians, residuals = self._linearize(
                source, target, rotation, scale, offset, constraints
            )
            weighted = np.swapaxes(jacobians, 1, 2) @ correspondences.information
            normal = np.sum(weighted @ jacobians, axis=0)
            gradient = np.sum(weighted @ residuals[:, :, np.newaxis], axis=0)[:, 0]
            step = self._gauss_newton_step(normal, gradient)
            translation_step = float(np.linalg.norm(step[-3:], np.inf)) / target_size
            angle_step = (
                float(np.linalg.norm(step[:-3], np.inf)) if len(step) > 3 else 0.0
            )
            is_converged = max(translation_step, angle_step) < self.step_tolerance
            is_accepted = False
            for _ in range(_MAXIMUM_HALVINGS):
                candidate = self._updated(rotation, scale, offset, step, constraints)
                candidate_cost = self._cost(correspondences, source, target, *candidate)
                if candidate_cost <= cost * (1.0 + _COST_ROUNDING):
                    rotation, scale, offset = candidate
                    cost = candidate_cost
                    is_accepted = True
                    break
                step = 0.5 * step
            if is_converged or not is_accepted:
                break
        translation = target_mean + offset - scale * (rotation @ source_mean)
        return Similarity(scale=scale, rotation=rotation, translation=translation)

    def _gauss_newton_step(
        self, normal: Float64Array, gradient: Float64Array
    ) -> Float64Array:
        """Solve the Jacobi-equilibrated normal equations, checking their condition."""
        diagonal = np.diagonal(normal)
        if not np.all(diagonal > 0.0):
            raise ValueError(
                "the information of the pairs does not determine the transform"
            )
        equilibration = 1.0 / np.sqrt(diagonal)
        equilibrated = equilibration[:, np.newaxis] * normal * equilibration
        eigenvalues = np.linalg.eigvalsh(equilibrated)
        if not eigenvalues[0] * self.condition_limit > eigenvalues[-1]:
            raise ValueError(
                "the information of the pairs does not determine the transform"
            )
        return np.asarray(
            -equilibration * np.linalg.solve(equilibrated, equilibration * gradient),
            dtype=np.float64,
        )

    @staticmethod
    def _cost(
        correspondences: PointCorrespondences,
        source: Float64Array,
        target: Float64Array,
        rotation: Float64Array,
        scale: float,
        offset: Float64Array,
    ) -> float:
        """Return the sum of squared Mahalanobis distances."""
        residuals = scale * source @ rotation.T + offset - target
        return float(np.sum(correspondences.squared_mahalanobis(residuals)))

    @staticmethod
    def _linearize(
        source: Float64Array,
        target: Float64Array,
        rotation: Float64Array,
        scale: float,
        offset: Float64Array,
        constraints: AlignmentConstraints,
    ) -> tuple[Float64Array, Float64Array]:
        """Return the Jacobians (N, 3, k) and residuals (N, 3) of the free parameters."""
        rotated = scale * source @ rotation.T
        residuals = rotated + offset - target
        count = len(source)
        columns: list[Float64Array] = []
        match constraints.rotation:
            case RotationConstraint.FREE:
                columns.append(
                    -np.cross(rotated[:, :, np.newaxis], np.eye(3)[np.newaxis], axis=1)
                )
            case RotationConstraint.VERTICAL_AXIS:
                columns.append(
                    np.cross(constraints.vertical_axis, rotated)[:, :, np.newaxis]
                )
            case RotationConstraint.FIXED:
                pass
        match constraints.scale:
            case ScaleConstraint.FREE:
                columns.append(rotated[:, :, np.newaxis])
            case ScaleConstraint.FIXED:
                pass
        columns.append(np.broadcast_to(np.eye(3), (count, 3, 3)))
        return np.concatenate(columns, axis=2), residuals

    @staticmethod
    def _updated(
        rotation: Float64Array,
        scale: float,
        offset: Float64Array,
        step: Float64Array,
        constraints: AlignmentConstraints,
    ) -> tuple[Float64Array, float, Float64Array]:
        """Apply a step of the free parameters."""
        index = 0
        match constraints.rotation:
            case RotationConstraint.FREE:
                rotation_vector = step[:3]
                index = 3
            case RotationConstraint.VERTICAL_AXIS:
                rotation_vector = constraints.vertical_axis * step[:1]
                index = 1
            case RotationConstraint.FIXED:
                rotation_vector = np.zeros(3)
        increment = RotationMatrix.from_rotation(
            RotationVector(value=rotation_vector)
        ).value
        match constraints.scale:
            case ScaleConstraint.FREE:
                scale = scale * float(np.exp(step[index : index + 1]).reshape(()))
            case ScaleConstraint.FIXED:
                pass
        return increment @ rotation, scale, offset + step[-3:]
