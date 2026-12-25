from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from camera_parameter import (
    BatchCameraParameter,
    CoordinateHandedness,
    PinholeCameraModel,
    PixelOrigin,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from geo_coordinate import (
    GeoCoordinate,
    GeodeticCrs,
    JapanPlaneRectangularZone,
    LocalTangentPlane,
)
from handedness_rotation import SingleHandedRotation
from multi_view_geometry import Similarity
from rotation import RotationMatrices, RotationMatrix

from georeferencing import (
    ConstantGeoidUndulation,
    ControlPointObservations,
    ControlPoints,
    SpatialReference,
    VerticalReference,
)

from .random_similarity import RandomSimilarity

NADIR = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


@dataclass(frozen=True)
class ControlScene:
    """Nadir images of surveyed ground points, with the reconstruction in a model frame."""

    frame: LocalTangentPlane
    truth: Similarity
    local_points: Float64Array
    model_cameras: BatchCameraParameter[PinholeCameraModel, RotationMatrix]
    observations: ControlPointObservations
    control: ControlPoints

    @classmethod
    def generate(
        cls,
        survey_sigma: float = 0.0,
        pixel_sigma: float = 0.0,
        is_check_point: BoolArray | None = None,
        seed: int = 0,
    ) -> ControlScene:
        generator = np.random.default_rng(seed)
        frame = LocalTangentPlane(
            GeoCoordinate.from_degrees(35.68, 139.77),
            40.0,
            geodetic_crs=GeodeticCrs.WGS84,
        )
        local_points = np.column_stack(
            [generator.uniform(-150.0, 150.0, (8, 2)), generator.uniform(0.0, 20.0, 8)]
        )
        grid = np.stack(
            np.meshgrid([-100.0, 0.0, 100.0], [-60.0, 60.0]), axis=-1
        ).reshape(-1, 2)
        centers = np.column_stack([grid, np.full(len(grid), 250.0)])
        intrinsic = SingleIntrinsic(
            camera_model=PinholeCameraModel.create(
                fx=2000.0, fy=2000.0, cx=2000.0, cy=1500.0
            ),
            image_size=np.array([4000, 3000]),
            pixel_origin=PixelOrigin.CENTER,
        )
        cameras = [
            SingleCameraParameter(
                intrinsic=intrinsic,
                extrinsic=SingleExtrinsic(
                    rotation=SingleHandedRotation(
                        rotation=RotationMatrix(value=NADIR),
                        coordinate_handedness=CoordinateHandedness.RIGHT,
                    ),
                    translation=-NADIR @ center.reshape(3),
                ),
            )
            for center in np.split(centers, len(centers))
        ]
        local_cameras = BatchCameraParameter.from_cameras(cameras, RotationMatrices)
        projected = local_cameras.project(local_points)
        image_indices, point_indices = np.nonzero(projected.is_valid)
        pixels = projected.pixels[image_indices, point_indices]
        pixels = pixels + generator.normal(scale=pixel_sigma, size=pixels.shape)
        truth = RandomSimilarity(seed + 1).similarity
        model_cameras = truth.inverse.transform_camera(local_cameras)
        surveyed = local_points + generator.normal(
            scale=survey_sigma, size=local_points.shape
        )
        reference = SpatialReference(
            JapanPlaneRectangularZone(9),
            VerticalReference.orthometric(
                ConstantGeoidUndulation(36.7, GeodeticCrs.JGD2011)
            ),
        )
        coordinates = reference.from_geodetic(frame.from_local(surveyed))
        control = ControlPoints(
            names=tuple(f"GCP{index}" for index in range(8)),
            coordinates=coordinates,
            spatial_reference=reference,
            horizontal_sigma=np.full(8, max(survey_sigma, 0.01)),
            vertical_sigma=np.full(8, max(survey_sigma, 0.01) * 1.5),
            is_check_point=np.zeros(8, dtype=np.bool_)
            if is_check_point is None
            else is_check_point,
        )
        return cls(
            frame=frame,
            truth=truth,
            local_points=local_points,
            model_cameras=model_cameras,
            observations=ControlPointObservations(
                image_indices.astype(np.intp), point_indices.astype(np.intp), pixels
            ),
            control=control,
        )
