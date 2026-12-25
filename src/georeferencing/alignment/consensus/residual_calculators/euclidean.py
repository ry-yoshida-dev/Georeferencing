from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from sample_consensus import ResidualCalculator

from ...similarities import Similarities
from ..correspondence_rows import CorrespondenceRows


@dataclass(frozen=True)
class EuclideanResidualCalculator(ResidualCalculator):
    """Distance in target units between each transformed source point and its target."""

    @property
    @override
    def degrees_of_freedom(self) -> int:
        """
        Return the degrees of freedom of a 3D point-to-point distance.

        Returns
        -------
        int
            3.
        """
        return 3

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the distance of every pair under every transform.

        Parameters
        ----------
        parameters : Float64Array
            Transforms as rows of 13 parameters, shape (K, 13).
        rows : Float64Array
            Pairs laid out by `CorrespondenceRows`, shape (N, 16).

        Returns
        -------
        Float64Array
            Distances, shape (K, N).
        """
        errors = Similarities.from_parameters(parameters).apply(
            CorrespondenceRows.source(rows)
        ) - CorrespondenceRows.target(rows)
        return np.linalg.norm(errors, axis=2)
