from __future__ import annotations

from dataclasses import dataclass

from multi_view_geometry import AlignmentResult

from ..accuracy import PointResiduals
from ..georeference import Georeference


@dataclass(frozen=True)
class PositionPriorGeoreference:
    """
    A georeference fitted to measured camera positions, with the error of each.

    Parameters
    ----------
    georeference : Georeference
        The fitted placement of the reconstruction.
    alignment : AlignmentResult
        The fit, with one entry per prior in the order of the priors.
    cameras : PointResiduals
        East, north, and up errors of the georeferenced antenna of each image with
        a prior, named by image index; rejected fixes are marked as outliers.
    """

    georeference: Georeference
    alignment: AlignmentResult
    cameras: PointResiduals
