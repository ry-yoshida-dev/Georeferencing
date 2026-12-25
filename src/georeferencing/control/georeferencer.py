from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, Float64Array
from camera_parameter import BatchCameraParameter, CameraModel
from geo_coordinate import LocalTangentPlane
from multi_view_geometry import SimilarityAligner
from rotation import SingleRotation

from ..accuracy import AccuracyReport, PointResiduals
from ..frames import GeodeticMeasurements
from ..georeference import Georeference
from ..priors import CameraPriors
from .observations import ControlPointObservations
from .points import ControlPoints
from .result import ControlPointGeoreference
from .triangulator import ControlPointTriangulator


@dataclass(frozen=True)
class ControlPointGeoreferencer:
    """
    Georeferences a reconstruction by its control points and reports the accuracy.

    The control points, weighted by their survey accuracy, determine the similarity
    from model to local coordinates; check points are left out of the fit. Measured
    camera positions may join the fit, each weighted by the accuracy of its fix, as
    a GNSS-assisted block with a few control points is adjusted. Errors of all of
    them are reported in the east, north, and up axes of each measured point.

    Parameters
    ----------
    aligner : SimilarityAligner, default SimilarityAligner()
        How the transform is fitted; give it `RobustAlignmentParameters` to reject
        mismarked control points.
    triangulator : ControlPointTriangulator, default ControlPointTriangulator()
        How points are intersected from image observations.
    """

    aligner: SimilarityAligner = field(default_factory=SimilarityAligner)
    triangulator: ControlPointTriangulator = field(
        default_factory=ControlPointTriangulator
    )

    def georeference[M: CameraModel, S: SingleRotation](
        self,
        control: ControlPoints,
        model_points: npt.ArrayLike,
        is_valid: npt.ArrayLike,
        frame: LocalTangentPlane,
        camera_priors: CameraPriors[M, S] | None = None,
    ) -> ControlPointGeoreference:
        """
        Fit the georeference to control points known in model coordinates.

        Parameters
        ----------
        control : ControlPoints
            Surveyed control and check points.
        model_points : array_like
            The same points in model coordinates, shape (N, 3); rows that are not
            valid may hold anything finite or NaN.
        is_valid : array_like
            Whether each model point is known, shape (N,).
        frame : LocalTangentPlane
            The plane to align in; it must carry its datum.
        camera_priors : CameraPriors | None, default None
            Measured camera positions fitted together with the control points, on
            the datum of ``frame``; ``None`` for control points alone.

        Returns
        -------
        ControlPointGeoreference
            The georeference, the fit, and the accuracy report.

        Raises
        ------
        ValueError
            If the shapes disagree, the plane has no datum or another one than the
            priors, or the valid control points and priors do not determine a
            transform.
        """
        points = np.asarray(model_points, dtype=np.float64)
        is_known = np.asarray(is_valid, dtype=np.bool_)
        if points.shape != (control.count, 3) or is_known.shape != (control.count,):
            raise ValueError(
                f"model_points and is_valid must have shapes ({control.count}, 3) and "
                + f"({control.count},), got {points.shape} and {is_known.shape}"
            )
        is_known = is_known & np.all(np.isfinite(points), axis=1)
        measurements = control.measurements_in(frame)
        local = measurements.to_local(frame)
        control_indices = np.flatnonzero(is_known & ~control.is_check_point)
        pairs = local.subset(control_indices).paired_with(points[control_indices])
        alignment = (
            self.aligner.align(pairs)
            if camera_priors is None
            else camera_priors.align(self.aligner, frame, pairs)
        )
        georeference = Georeference(frame, alignment.similarity)
        known_points = np.where(is_known[:, np.newaxis], points, 0.0)
        errors = measurements.east_north_up_errors(
            frame, georeference.to_local(known_points)
        )
        sigmas = measurements.east_north_up_sigmas(
            frame, alignment.point_covariances(known_points)
        )
        is_inlier = np.ones(control.count, dtype=np.bool_)
        is_inlier[control_indices] = alignment.is_inlier[: len(control_indices)]
        report = AccuracyReport(
            control=self._residuals(
                control,
                measurements,
                errors,
                sigmas,
                is_inlier,
                is_known & ~control.is_check_point,
            ),
            check=self._residuals(
                control,
                measurements,
                errors,
                sigmas,
                is_inlier,
                is_known & control.is_check_point,
            ),
            cameras=None
            if camera_priors is None
            else camera_priors.residuals(
                georeference, alignment, alignment.is_inlier[len(control_indices) :]
            ),
        )
        return ControlPointGeoreference(
            georeference, alignment, control_indices, report
        )

    def georeference_observations[M: CameraModel, S: SingleRotation](
        self,
        control: ControlPoints,
        cameras: BatchCameraParameter[M, S],
        observations: ControlPointObservations,
        frame: LocalTangentPlane,
        camera_priors: CameraPriors[M, S] | None = None,
    ) -> ControlPointGeoreference:
        """
        Triangulate control points from image observations, then fit the georeference.

        Parameters
        ----------
        control : ControlPoints
            Surveyed control and check points.
        cameras : BatchCameraParameter
            Cameras of the reconstruction, in model coordinates.
        observations : ControlPointObservations
            Marked pixels of the points, indexed into ``control``.
        frame : LocalTangentPlane
            The plane to align in; it must carry its datum.
        camera_priors : CameraPriors | None, default None
            Measured positions of the same cameras fitted together with the control
            points, on the datum of ``frame``; ``None`` for control points alone.

        Returns
        -------
        ControlPointGeoreference
            The georeference, the fit, and the accuracy report.

        Raises
        ------
        ValueError
            If an index is out of range, the plane has no datum or another one than
            the priors, or the triangulated control points and priors do not
            determine a transform.
        """
        triangulated = self.triangulator.triangulate(
            cameras, observations, control.count
        )
        result = self.georeference(
            control, triangulated.points, triangulated.is_valid, frame, camera_priors
        )
        return replace(result, triangulated=triangulated)

    @staticmethod
    def _residuals(
        control: ControlPoints,
        measurements: GeodeticMeasurements,
        errors: Float64Array,
        sigmas: Float64Array,
        is_inlier: BoolArray,
        is_selected: BoolArray,
    ) -> PointResiduals:
        """Gather the errors of selected points."""
        indices = np.flatnonzero(is_selected)
        return PointResiduals(
            names=tuple(control.names[index] for index in indices.tolist()),
            errors=errors[indices],
            predicted_sigma=sigmas[indices],
            is_horizontal_measured=measurements.is_horizontal_measured[indices],
            is_height_measured=measurements.is_height_measured[indices],
            is_inlier=is_inlier[indices],
        )
