from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from sample_consensus import ResidualCalculator

from ...similarities import Similarities
from ..correspondence_rows import CorrespondenceRows


@dataclass(frozen=True)
class MahalanobisResidualCalculator(ResidualCalculator):
    """
    Mahalanobis length of each error under its target's information.

    Errors are measured in standard deviations, so one threshold suits pairs of very
    different accuracy, such as GPS fixes of varying dilution of precision.

    The residual always counts three degrees of freedom, which MAGSAC++ uses to
    marginalize the noise scale. A pair whose information is singular, such as a fix
    without a measured height, has fewer but is scored as if it had three,
    which makes MAGSAC++ slightly more tolerant of it; classification by the
    threshold is unaffected.
    """

    @property
    @override
    def degrees_of_freedom(self) -> int:
        """
        Return the degrees of freedom of a whitened 3D error.

        Returns
        -------
        int
            3.
        """
        return 3

    @override
    def calculate(self, parameters: Float64Array, rows: Float64Array) -> Float64Array:
        """
        Return the Mahalanobis length of every pair under every transform.

        Parameters
        ----------
        parameters : Float64Array
            Transforms as rows of 13 parameters, shape (K, 13).
        rows : Float64Array
            Pairs laid out by `CorrespondenceRows`, shape (N, 16).

        Returns
        -------
        Float64Array
            Lengths in standard deviations, shape (K, N).
        """
        errors = Similarities.from_parameters(parameters).apply(
            CorrespondenceRows.source(rows)
        ) - CorrespondenceRows.target(rows)
        whitened = (CorrespondenceRows.whitening(rows) @ errors[:, :, :, np.newaxis])[
            ..., 0
        ]
        return np.linalg.norm(whitened, axis=2)
