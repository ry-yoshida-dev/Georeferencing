from __future__ import annotations

from dataclasses import dataclass

from .point_residuals import PointResiduals


@dataclass(frozen=True)
class AccuracyReport:
    """
    Accuracy of a georeference at its control and check points.

    Control point errors show how well the transform fits the points it was fitted
    to; check point errors, independent of the fit, show its true accuracy.

    Parameters
    ----------
    control : PointResiduals
        Errors of the valid control points.
    check : PointResiduals
        Errors of the valid check points.
    """

    control: PointResiduals
    check: PointResiduals
