from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array
from camera_parameter import BatchCameraParameter, CameraModel
from geo_coordinate import LocalTangentPlane
from multi_view_geometry import AlignmentResult, PointCorrespondences, SimilarityAligner
from rotation import SingleRotation

from ..accuracy import PointResiduals
from ..georeference import Georeference
from .lever_arm import AntennaLeverArm
from .positions import PositionPriors


@dataclass(frozen=True, eq=False)
class CameraPriors[M: CameraModel, S: SingleRotation]:
    """
    Cameras of a reconstruction paired with the measured positions of their antennas.

    Parameters
    ----------
    cameras : BatchCameraParameter
        Cameras of the reconstruction in model coordinates, in image order.
    priors : PositionPriors
        Measured antenna positions of some images, indexed into ``cameras``.
    lever_arm : AntennaLeverArm, default AntennaLeverArm()
        Offset of the antenna from each camera centre.

    Raises
    ------
    ValueError
        If an image index of ``priors`` is not a camera.
    """

    cameras: BatchCameraParameter[M, S]
    priors: PositionPriors
    lever_arm: AntennaLeverArm = field(default_factory=AntennaLeverArm)

    def __post_init__(self) -> None:
        """Validate that every prior has a camera."""
        if self.priors.count > 0 and int(np.max(self.priors.image_indices)) >= len(
            self.cameras
        ):
            raise ValueError(
                f"image indices must be below the {len(self.cameras)} cameras"
            )

    def antenna_points(self, scale: float) -> Float64Array:
        """
        Return the antenna positions of the images with a prior.

        Parameters
        ----------
        scale : float
            Meters per model unit.

        Returns
        -------
        Float64Array
            Antenna positions in model coordinates, in the order of the priors,
            shape (K, 3).

        Raises
        ------
        ValueError
            If ``scale`` is not positive and finite.
        """
        extrinsic = self.cameras.extrinsic[self.priors.image_indices]
        return self.lever_arm.antenna_points(extrinsic, scale)

    def align(
        self,
        aligner: SimilarityAligner,
        frame: LocalTangentPlane,
        fixed: PointCorrespondences | None = None,
    ) -> AlignmentResult:
        """
        Fit the transform into a plane to the antenna positions and other pairs.

        Without a lever arm one fit suffices; with one, the first fit uses the camera
        centres, the second the antennas placed by its scale, and each further fit
        the antennas placed by the scale at which the secant through the last two
        reproduces itself, or by the last scale if the last two fits keep different
        pairs, until the scale settles. Placing them by the latest scale
        alone would settle slowly, or not at all, for cameras around a point with an
        offset of a third of their distance to it or more.

        Parameters
        ----------
        aligner : SimilarityAligner
            How the transform is fitted.
        frame : LocalTangentPlane
            A plane on the datum of the priors.
        fixed : PointCorrespondences | None, default None
            Other pairs fitted together with the antennas, such as control points,
            placed first in the result.

        Returns
        -------
        AlignmentResult
            The fit, with the pairs of ``fixed`` first and the antennas after them
            in the order of the priors.

        Raises
        ------
        ValueError
            If the plane is on another datum or the pairs do not determine a
            transform.
        """
        local = self.priors.to_local(frame)
        extrinsic = self.cameras.extrinsic[self.priors.image_indices]
        centers = np.asarray(extrinsic.camera_center, dtype=np.float64)
        result = aligner.align(self._pairs(local.paired_with(centers), fixed))
        if self.lever_arm.is_centered:
            return result
        # The antennas are linear in the inverse scale, zero for the camera centres.
        last, inverse = 0.0, 1.0 / result.similarity.scale
        last_change = inverse
        for _ in range(self.lever_arm.iterations):
            scale = 1.0 / inverse
            antennas = self.lever_arm.antenna_points(extrinsic, scale)
            is_inlier = result.is_inlier
            result = aligner.align(self._pairs(local.paired_with(antennas), fixed))
            if abs(result.similarity.scale - scale) <= self.lever_arm.tolerance * scale:
                break
            fitted = 1.0 / result.similarity.scale
            change = fitted - inverse
            # Fits to different inliers do not lie on one secant.
            settled = (
                inverse - change * (inverse - last) / (change - last_change)
                if change != last_change and np.array_equal(is_inlier, result.is_inlier)
                else fitted
            )
            last, last_change = inverse, change
            inverse = settled if 0.0 < settled < math.inf else fitted
        return result

    def residuals(
        self,
        georeference: Georeference,
        alignment: AlignmentResult,
        is_inlier: BoolArray,
    ) -> PointResiduals:
        """
        Return the errors of the georeferenced antennas against their priors.

        Parameters
        ----------
        georeference : Georeference
            The fitted placement of the reconstruction.
        alignment : AlignmentResult
            The fit of the georeference, whose precision is carried to the antennas.
        is_inlier : BoolArray
            Whether each prior agrees with the fit, shape (K,).

        Returns
        -------
        PointResiduals
            East, north, and up errors at each measured antenna, named by image
            index.

        Raises
        ------
        ValueError
            If ``is_inlier`` is misshapen or the georeference is on another datum.
        """
        measurements = self.priors.measurements
        antennas = self.antenna_points(georeference.similarity.scale)
        estimated = georeference.to_local(antennas)
        return PointResiduals(
            names=tuple(np.char.mod("%d", self.priors.image_indices)),
            errors=measurements.east_north_up_errors(georeference.frame, estimated),
            predicted_sigma=measurements.east_north_up_sigmas(
                georeference.frame, alignment.point_covariances(antennas)
            ),
            is_horizontal_measured=measurements.is_horizontal_measured,
            is_height_measured=measurements.is_height_measured,
            is_inlier=is_inlier,
        )

    @staticmethod
    def _pairs(
        antennas: PointCorrespondences, fixed: PointCorrespondences | None
    ) -> PointCorrespondences:
        """Put other pairs before the antennas."""
        if fixed is None:
            return antennas
        return PointCorrespondences.concatenate([fixed, antennas])
