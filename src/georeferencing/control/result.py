from __future__ import annotations

from dataclasses import dataclass

from array_type import IndexArray
from multi_view_geometry import AlignmentResult

from ..accuracy import AccuracyReport
from ..georeference import Georeference
from .triangulated_control_points import TriangulatedControlPoints


@dataclass(frozen=True)
class ControlPointGeoreference:
    """
    A georeference fitted to control points, with its accuracy.

    Parameters
    ----------
    georeference : Georeference
        The fitted placement of the reconstruction.
    alignment : AlignmentResult
        The fit, with one entry per control point in ``control_indices``, then one
        per camera prior when they joined the fit.
    control_indices : IndexArray
        Indices of the valid control points the fit used, in their order.
    report : AccuracyReport
        Errors at the valid control and check points.
    triangulated : TriangulatedControlPoints | None, default None
        The points intersected from image observations with their quality, or
        ``None`` when model coordinates were given directly.
    """

    georeference: Georeference
    alignment: AlignmentResult
    control_indices: IndexArray
    report: AccuracyReport
    triangulated: TriangulatedControlPoints | None = None
