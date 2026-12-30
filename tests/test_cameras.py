import math

import numpy as np
import pytest
from array_type import Float64Array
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
from rotation import RotationMatrices, RotationMatrix, RotationVectors

from georeferencing import (
    CameraAngleConvention,
    Georeference,
    MapNorth,
    SpatialReference,
    VerticalReference,
)

from .control_scene import ControlScene

SQRT_HALF = math.sqrt(0.5)
# Columns: image right, image down, and optical axis in east, north, up.
NADIR_TOP_NORTH = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
NADIR_TOP_EAST = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
LEVEL_NORTH_EAST = np.array(
    [[SQRT_HALF, 0.0, SQRT_HALF], [-SQRT_HALF, 0.0, SQRT_HALF], [0.0, -1.0, 0.0]]
)
LEVEL_NORTH = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def cameras_at(
    centers: list[Float64Array], camera_to_world: list[Float64Array]
) -> BatchCameraParameter[PinholeCameraModel, RotationMatrix]:
    intrinsic = SingleIntrinsic(
        camera_model=PinholeCameraModel.create(
            fx=1000.0, fy=1000.0, cx=500.0, cy=500.0
        ),
        image_size=np.array([1000, 1000]),
        pixel_origin=PixelOrigin.CENTER,
    )
    cameras = [
        SingleCameraParameter(
            intrinsic=intrinsic,
            extrinsic=SingleExtrinsic(
                rotation=SingleHandedRotation(
                    rotation=RotationMatrix(value=rotation.T),
                    coordinate_handedness=CoordinateHandedness.RIGHT,
                ),
                translation=-rotation.T @ center,
            ),
        )
        for center, rotation in zip(centers, camera_to_world, strict=True)
    ]
    return BatchCameraParameter.from_cameras(cameras, RotationMatrices)


def test_angles_follow_their_conventions() -> None:
    frame = LocalTangentPlane(
        GeoCoordinate.from_degrees(35.68, 139.77), geodetic_crs=GeodeticCrs.WGS84
    )
    rotations = [NADIR_TOP_NORTH, NADIR_TOP_EAST, LEVEL_NORTH_EAST]
    cameras = cameras_at([np.zeros(3)] * 3, rotations)
    poses = Georeference(frame, Similarity.identity()).camera_poses(
        cameras, SpatialReference(GeodeticCrs.WGS84, VerticalReference.ellipsoidal())
    )
    np.testing.assert_allclose(
        poses.angles(CameraAngleConvention.OMEGA_PHI_KAPPA)[:2],
        [[0.0, 0.0, 0.0], [0.0, 0.0, -90.0]],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        poses.angles(CameraAngleConvention.YAW_PITCH_ROLL),
        [[0.0, -90.0, 0.0], [90.0, -90.0, 0.0], [45.0, 0.0, 0.0]],
        atol=1e-6,
    )
    np.testing.assert_allclose(poses.positions[:, 2], 0.0, atol=1e-6)


def _turns(axis: int, degrees: Float64Array) -> Float64Array:
    """Return the rotation matrices about one axis, shape (N, 3, 3)."""
    vectors = np.zeros((len(degrees), 3))
    vectors[:, axis] = np.radians(degrees)
    return np.asarray(RotationVectors(value=vectors).rotation_matrix, dtype=np.float64)


@pytest.mark.parametrize("middle", [-90.0, 90.0])
@pytest.mark.parametrize("convention", CameraAngleConvention)
def test_angles_at_gimbal_lock_describe_the_attitude(
    convention: CameraAngleConvention, middle: float
) -> None:
    """Rounding of a nadir view, or of one along east, does not turn the image."""
    generator = np.random.default_rng(0)
    first: Float64Array = generator.uniform(-180.0, 180.0, 200)
    last: Float64Array = generator.uniform(-180.0, 180.0, 200)
    order = [0, 1, 2]
    left, right = np.eye(3), np.diag([1.0, -1.0, -1.0])
    if convention is CameraAngleConvention.YAW_PITCH_ROLL:
        order = [2, 1, 0]
        left = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        right = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def attitudes(angles: Float64Array) -> Float64Array:
        turns = [_turns(axis, angles[:, index]) for index, axis in enumerate(order)]
        return left @ turns[0] @ turns[1] @ turns[2] @ right

    rotations = attitudes(np.column_stack([first, np.full(200, middle), last]))
    # The rounding of a pose that went through another frame.
    frames = _turns(0, first) @ _turns(1, last)
    rotations = np.swapaxes(frames, 1, 2) @ (frames @ rotations)
    angles = convention.angles(rotations)
    np.testing.assert_allclose(angles[:, 1], middle, atol=1e-9)
    np.testing.assert_allclose(attitudes(angles), rotations, atol=1e-9)


def test_grid_north_turns_by_the_meridian_convergence() -> None:
    # West of the central meridian of zone IX, grid north lies west of true north.
    frame = LocalTangentPlane(
        GeoCoordinate.from_degrees(35.68, 139.2), geodetic_crs=GeodeticCrs.WGS84
    )
    reference = SpatialReference(
        JapanPlaneRectangularZone(9), VerticalReference.ellipsoidal()
    )
    georeference = Georeference(frame, Similarity.identity())
    cameras = cameras_at([np.zeros(3)], [LEVEL_NORTH])
    true_yaw = georeference.camera_poses(cameras, reference, MapNorth.TRUE).angles(
        CameraAngleConvention.YAW_PITCH_ROLL
    )
    grid = georeference.camera_poses(cameras, reference)
    grid_yaw = grid.angles(CameraAngleConvention.YAW_PITCH_ROLL)
    np.testing.assert_allclose(true_yaw, [[0.0, 0.0, 0.0]], atol=1e-9)
    # The grid bearing of true north, from map coordinates of points on the meridian.
    meridian = georeference.to_world(
        frame.to_local(
            frame.from_local(np.array([[0.0, -500.0, 0.0], [0.0, 500.0, 0.0]]))
        ),
        reference,
    )
    step: Float64Array = np.diff(meridian, axis=0)
    bearing: Float64Array = np.degrees(np.arctan2(step[:, 0:1], step[:, 1:2]))[:, 0]
    assert bool(np.all(np.greater(bearing, 0.3)))
    np.testing.assert_allclose(grid_yaw[:, 0], bearing, atol=1e-4)
    np.testing.assert_allclose(grid_yaw[:, 1:], 0.0, atol=1e-9)


def test_poses_place_cameras_in_world_coordinates() -> None:
    scene = ControlScene.generate()
    georeference = Georeference(scene.frame, scene.truth)
    reference = scene.control.spatial_reference
    poses = georeference.camera_poses(scene.model_cameras, reference)
    centers = np.asarray(scene.model_cameras.extrinsic.camera_center, dtype=np.float64)
    np.testing.assert_allclose(
        poses.positions, georeference.to_world(centers, reference), atol=1e-6
    )
    assert poses.count == 6 and poses.north is MapNorth.GRID
    # Nadir images with their tops to true north at the origin of the frame; up to
    # 150 m away, the normal of the ellipsoid tilts by about 0.001 degree.
    angles = poses.angles(CameraAngleConvention.OMEGA_PHI_KAPPA)
    true = georeference.camera_poses(scene.model_cameras, reference, MapNorth.TRUE)
    np.testing.assert_allclose(
        true.angles(CameraAngleConvention.OMEGA_PHI_KAPPA), 0.0, atol=2e-3
    )
    convergence = reference.meridian_convergence(
        georeference.to_geodetic(centers).coordinates, GeodeticCrs.WGS84
    )
    np.testing.assert_allclose(angles[:, 2], convergence, atol=2e-3)
    assert bool(np.all(np.greater(np.abs(convergence), 0.01)))
    with pytest.raises(ValueError, match="shape"):
        _ = CameraAngleConvention.YAW_PITCH_ROLL.angles(np.zeros((3, 3)))
