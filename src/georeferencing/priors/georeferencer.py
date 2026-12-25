from __future__ import annotations

from dataclasses import dataclass, field

from camera_parameter import CameraModel
from geo_coordinate import LocalTangentPlane
from multi_view_geometry import RobustAlignmentParameters, SimilarityAligner
from rotation import SingleRotation

from ..georeference import Georeference
from .camera_priors import CameraPriors
from .result import PositionPriorGeoreference


def _robust_aligner() -> SimilarityAligner:
    """Return an aligner that rejects wrong fixes."""
    return SimilarityAligner(robust=RobustAlignmentParameters())


@dataclass(frozen=True)
class PositionPriorGeoreferencer:
    """
    Georeferences a reconstruction by the measured positions of its cameras.

    The camera centres, or the antennas a lever arm places beside them, are aligned
    to the GNSS positions of their images, weighted by the accuracy of every fix,
    and the error of each camera is reported in the east, north, and up axes of its
    fix.

    Parameters
    ----------
    aligner : SimilarityAligner, default SimilarityAligner(robust=RobustAlignmentParameters())
        How the transform is fitted; robust by default, since a few fixes of a
        flight are often off by meters.
    """

    aligner: SimilarityAligner = field(default_factory=_robust_aligner)

    def georeference[M: CameraModel, S: SingleRotation](
        self,
        camera_priors: CameraPriors[M, S],
        frame: LocalTangentPlane | None = None,
    ) -> PositionPriorGeoreference:
        """
        Fit the georeference to the measured positions of cameras.

        Parameters
        ----------
        camera_priors : CameraPriors
            Cameras of the reconstruction with the measured positions of their
            antennas.
        frame : LocalTangentPlane | None, default None
            The plane to align in, on the datum of the priors; ``None`` for one
            at the median of the priors.

        Returns
        -------
        PositionPriorGeoreference
            The georeference, the fit, and the error of each camera.

        Raises
        ------
        ValueError
            If there is no prior, the plane is on another datum, or the priors do
            not determine a transform.
        """
        plane = camera_priors.priors.tangent_frame() if frame is None else frame
        alignment = camera_priors.align(self.aligner, plane)
        georeference = Georeference(plane, alignment.similarity)
        return PositionPriorGeoreference(
            georeference,
            alignment,
            camera_priors.residuals(georeference, alignment, alignment.is_inlier),
        )
