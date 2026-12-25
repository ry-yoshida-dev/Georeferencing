from __future__ import annotations

from dataclasses import dataclass

from array_type import IndexArray

from ..alignment import AlignmentResult
from ..georeference import Georeference
from .accuracy_report import AccuracyReport


@dataclass(frozen=True)
class ControlPointGeoreference:
    """
    A georeference fitted to control points, with its accuracy.

    Parameters
    ----------
    georeference : Georeference
        The fitted placement of the reconstruction.
    alignment : AlignmentResult
        The fit, with one entry per control point in ``control_indices``.
    control_indices : IndexArray
        Indices of the valid control points the fit used, in their order.
    report : AccuracyReport
        Errors at the valid control and check points.
    """

    georeference: Georeference
    alignment: AlignmentResult
    control_indices: IndexArray
    report: AccuracyReport
