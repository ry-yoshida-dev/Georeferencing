from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from camera_parameter import BatchCameraParameter, CameraModel
from multi_view_geometry import RayTriangulator, TriangulationMethod, ViewRays
from rotation import SingleRotation

from .control_point_observations import ControlPointObservations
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
    method : TriangulationMethod, default TriangulationMethod.OPTIMAL_ANGULAR
        Which point the rays of a control point are intersected at.
    iterations : int, default 3
        Refinement steps of the iterative methods.
    condition_limit : float, default 1e12
        Largest condition number of a point's normal matrix; above it the point is
        undetermined.
    """

    method: TriangulationMethod = TriangulationMethod.OPTIMAL_ANGULAR
    iterations: int = 3
    condition_limit: float = 1e12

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
        triangulated = RayTriangulator(
            self.method, self.iterations, self.condition_limit
        ).triangulate(
            ViewRays(
                np.asarray(rays.origins[is_ray_valid, 0], dtype=np.float64),
                np.asarray(rays.directions[is_ray_valid, 0], dtype=np.float64),
            ),
            observations.point_indices[is_ray_valid],
            point_count,
        )
        points = np.asarray(triangulated.points, dtype=np.float64)
        projected = observing.project(
            np.nan_to_num(points[observations.point_indices])[:, np.newaxis]
        )
        errors = np.linalg.norm(projected.pixels[:, 0] - observations.pixels, axis=1)
        is_error_valid = (
            projected.is_valid[:, 0] & triangulated.is_valid[observations.point_indices]
        )
        return TriangulatedControlPoints(
            points=points,
            is_valid=triangulated.is_valid,
            triangulation_angles=triangulated.triangulation_angles,
            reprojection_errors=np.where(is_error_valid, errors, np.nan),
        )
