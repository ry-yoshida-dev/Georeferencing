from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from camera_parameter import (
    BatchCameraParameter,
    CameraModel,
    EquirectangularCameraModel,
)
from multi_view_geometry import RayTriangulator, ViewRays
from rotation import SingleRotation

from .observations import ControlPointObservations
from .triangulated_control_points import TriangulatedControlPoints


@dataclass(frozen=True)
class ControlPointTriangulator:
    """
    Intersects control points from their observations in calibrated images.

    Each marked pixel is unprojected to a world ray by its camera, so any camera
    model of CameraParameter works, and all points are intersected at once by
    MultiViewGeometry's `RayTriangulator`.

    Parameters
    ----------
    ray_triangulator : RayTriangulator, default RayTriangulator()
        Intersection of the rays of each point: method, refinement steps, and
        conditioning limit.
    minimum_triangulation_angle : float, default 1° in radians
        Smallest largest angle between two rays of a point; below it the depth along
        the rays is too uncertain for control, and the point is invalid.

    Raises
    ------
    ValueError
        If ``minimum_triangulation_angle`` is not within [0, π).
    """

    ray_triangulator: RayTriangulator = field(default_factory=RayTriangulator)
    minimum_triangulation_angle: float = math.radians(1.0)

    def __post_init__(self) -> None:
        """Validate the angle."""
        if not 0.0 <= self.minimum_triangulation_angle < math.pi:
            raise ValueError(
                "minimum_triangulation_angle must be within [0, π), "
                + f"got {self.minimum_triangulation_angle}"
            )

    def triangulate[M: CameraModel, S: SingleRotation](
        self,
        cameras: BatchCameraParameter[M, S],
        observations: ControlPointObservations,
        point_count: int,
    ) -> TriangulatedControlPoints:
        """
        Intersect the rays of every point.

        Parameters
        ----------
        cameras : BatchCameraParameter
            Cameras of all images, indexed by ``observations.image_indices``.
        observations : ControlPointObservations
            Marked pixels.
        point_count : int
            Number of points N; points without observations are undetermined.

        Returns
        -------
        TriangulatedControlPoints
            Points in the frame of the cameras with their quality.

        Raises
        ------
        ValueError
            If an index reaches the number of cameras or ``point_count``.
        """
        if observations.count > 0 and (
            int(observations.image_indices.max()) >= len(cameras)
            or int(observations.point_indices.max()) >= point_count
        ):
            raise ValueError(
                "observation indices must be below the camera and point counts"
            )
        observing = cameras[observations.image_indices]
        rays = observing.unproject(observations.pixels[:, np.newaxis])
        is_ray_valid = rays.is_valid[:, 0]
        triangulated = self.ray_triangulator.triangulate(
            ViewRays(
                np.asarray(rays.origins[is_ray_valid, 0], dtype=np.float64),
                np.asarray(rays.directions[is_ray_valid, 0], dtype=np.float64),
            ),
            observations.point_indices[is_ray_valid],
            point_count,
        )
        angles = np.asarray(triangulated.triangulation_angles, dtype=np.float64)
        is_valid = triangulated.is_valid & np.greater_equal(
            angles, self.minimum_triangulation_angle
        )
        points = np.where(
            is_valid[:, np.newaxis],
            np.asarray(triangulated.points, dtype=np.float64),
            np.nan,
        )
        projected = observing.project(
            np.nan_to_num(points[observations.point_indices])[:, np.newaxis]
        )
        differences = projected.pixels[:, 0] - observations.pixels
        model = observing.intrinsic.camera_model
        if isinstance(model, EquirectangularCameraModel):
            # A panorama continues at its opposite side, a turn away.
            turns = 2.0 * np.pi * np.asarray(model.fx, dtype=np.float64)
            differences[:, 0] -= turns * np.round(differences[:, 0] / turns)
        errors = np.linalg.norm(differences, axis=1)
        is_error_valid = projected.is_valid[:, 0] & is_valid[observations.point_indices]
        valid_indices = observations.point_indices[is_error_valid]
        counts = np.bincount(valid_indices, minlength=point_count)
        squares = np.bincount(
            valid_indices, weights=errors[is_error_valid] ** 2, minlength=point_count
        )
        return TriangulatedControlPoints(
            points=points,
            is_valid=is_valid,
            triangulation_angles=angles,
            reprojection_errors=np.where(is_error_valid, errors, np.nan),
            point_reprojection_errors=np.where(
                counts > 0, np.sqrt(squares / np.maximum(counts, 1)), np.nan
            ),
        )
