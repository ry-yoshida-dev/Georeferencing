from __future__ import annotations

from dataclasses import dataclass

from .point_residuals import PointResiduals


@dataclass(frozen=True)
class AccuracyReport:
    """
    Accuracy of a georeference at its control and check points and its cameras.

    Control point errors show how well the transform fits the points it was fitted
    to; check point errors, independent of the fit, show its true accuracy. Camera
    errors show how the measured camera positions that joined the fit agree with
    it.

    Parameters
    ----------
    control : PointResiduals
        Errors of the valid control points.
    check : PointResiduals
        Errors of the valid check points.
    cameras : PointResiduals | None, default None
        Errors of the measured camera positions, named by image index, or ``None``
        when no camera position joined the fit.
    """

    control: PointResiduals
    check: PointResiduals
    cameras: PointResiduals | None = None
