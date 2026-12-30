from dataclasses import replace

import numpy as np
import pytest
from array_type import Float64Array
from camera_parameter import (
    BatchCameraParameter,
    CoordinateHandedness,
    SingleCameraParameter,
    SingleExtrinsic,
)
from geo_coordinate import GeodeticCrs
from handedness_rotation import SingleHandedRotation
from multi_view_geometry import SimilarityAligner
from rotation import RotationMatrices, RotationMatrix

from georeferencing import (
    AntennaLeverArm,
    CameraPriors,
    ControlPointGeoreferencer,
    GeodeticMeasurements,
    PositionPriorGeoreferencer,
    PositionPriors,
)

from .control_scene import ControlScene

OFFSET = np.array([0.1, -0.2, 0.3])
CHECK = np.array([False, False, False, True, True, True, True, True])


def measured_antennas(scene: ControlScene, offset: Float64Array) -> PositionPriors:
    local_cameras = scene.truth.transform_camera(scene.model_cameras)
    count = len(local_cameras)
    antennas = local_cameras.extrinsic.transform_points_to_world(
        np.broadcast_to(offset, (count, 1, 3))
    )[:, 0]
    measurements = GeodeticMeasurements(
        scene.frame.from_local(np.asarray(antennas, dtype=np.float64)),
        np.full(count, 0.02),
        np.full(count, 0.03),
    )
    return PositionPriors(np.arange(count), measurements)


def posed(
    scene: ControlScene, rotations: Float64Array, centers: Float64Array
) -> ControlScene:
    """Return the scene with other cameras, given in local coordinates."""
    intrinsic = scene.model_cameras[0].intrinsic
    local_cameras = BatchCameraParameter.from_cameras(
        [
            SingleCameraParameter(
                intrinsic=intrinsic,
                extrinsic=SingleExtrinsic(
                    rotation=SingleHandedRotation(
                        rotation=RotationMatrix(value=rotation.reshape(3, 3)),
                        coordinate_handedness=CoordinateHandedness.RIGHT,
                    ),
                    translation=-(rotation @ center.reshape(3)).reshape(3),
                ),
            )
            for rotation, center in zip(
                np.split(rotations, len(rotations)),
                np.split(centers, len(centers)),
                strict=True,
            )
        ],
        RotationMatrices,
    )
    return replace(
        scene, model_cameras=scene.truth.inverse.transform_camera(local_cameras)
    )


def test_lever_arm_places_the_antenna_beside_the_camera() -> None:
    scene = ControlScene.generate()
    priors = measured_antennas(scene, OFFSET)
    exact = PositionPriorGeoreferencer().georeference(
        CameraPriors(scene.model_cameras, priors, AntennaLeverArm(OFFSET)), scene.frame
    )
    np.testing.assert_allclose(exact.cameras.errors, 0.0, atol=1e-6)
    assert exact.georeference.similarity.scale == pytest.approx(
        scene.truth.scale, rel=1e-9
    )
    assert exact.cameras.names == ("0", "1", "2", "3", "4", "5")
    # The nadir cameras share their attitude, so the misplaced antennas shift the
    # whole reconstruction instead of showing in the camera errors.
    model = scene.truth.inverse.apply(scene.local_points)
    np.testing.assert_allclose(
        exact.georeference.to_local(model), scene.local_points, atol=1e-6
    )
    ignored = PositionPriorGeoreferencer().georeference(
        CameraPriors(scene.model_cameras, priors), scene.frame
    )
    shift = ignored.georeference.to_local(model) - scene.local_points
    np.testing.assert_allclose(
        np.linalg.norm(shift, axis=1), np.linalg.norm(OFFSET), rtol=1e-6
    )


@pytest.mark.parametrize("share", [0.1, 0.3, 0.45, -0.6])
def test_antennas_far_ahead_of_cameras_around_a_point_settle(share: float) -> None:
    # Antennas ahead of cameras that look at one point shrink their ring, which looks
    # like another scale; one fit after the other settles as the share to the power.
    scene = ControlScene.generate()
    radius = 5.0
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    zeros = np.zeros(12)
    sines, cosines = np.sin(angles), np.cos(angles)
    # Rows: right, down, and forward, toward the axis of the ring.
    rotations = np.stack(
        [
            np.column_stack([-sines, cosines, zeros]),
            np.column_stack([zeros, zeros, zeros - 1.0]),
            np.column_stack([-cosines, -sines, zeros]),
        ],
        axis=1,
    )
    centers = np.column_stack([radius * cosines, radius * sines, 1.0 + cosines**2])
    ring = posed(scene, rotations, centers)
    offset = np.array([0.05, -0.1, share * radius])
    result = PositionPriorGeoreferencer(aligner=SimilarityAligner()).georeference(
        CameraPriors(
            ring.model_cameras, measured_antennas(ring, offset), AntennaLeverArm(offset)
        ),
        scene.frame,
    )
    assert result.georeference.similarity.scale == pytest.approx(
        scene.truth.scale, rel=1e-8
    )
    placed = result.georeference.transform_camera(ring.model_cameras).extrinsic
    np.testing.assert_allclose(placed.camera_center, centers, atol=1e-6)


def test_wrong_fixes_do_not_mislead_the_scale_of_a_long_lever_arm() -> None:
    # The first fits, their antennas misplaced, agree with few and changing fixes, so
    # their scales do not lie on one line.
    generator = np.random.default_rng(7)
    rotations = np.stack(
        [
            np.asarray(RotationMatrix.random(generator).value, dtype=np.float64)
            for _ in range(20)
        ]
    )
    centers = generator.normal(size=(20, 3))
    direction = np.array([0.3, 0.2, 0.9])
    offset = direction / np.linalg.norm(direction)
    scene = posed(ControlScene.generate(), rotations, centers)
    antennas = centers + offset @ rotations
    antennas += 0.02 * generator.normal(size=(20, 3))
    is_wrong = generator.random(20) < 0.2
    antennas[is_wrong] += 5.0 * generator.normal(size=(np.count_nonzero(is_wrong), 3))
    priors = PositionPriors(
        np.arange(20),
        GeodeticMeasurements(
            scene.frame.from_local(antennas), np.full(20, 0.02), np.full(20, 0.02)
        ),
    )
    result = PositionPriorGeoreferencer().georeference(
        CameraPriors(scene.model_cameras, priors, AntennaLeverArm(offset)), scene.frame
    )
    assert result.georeference.similarity.scale == pytest.approx(
        scene.truth.scale, rel=0.02
    )
    assert not np.any(result.cameras.is_inlier & is_wrong)


def test_wrong_fixes_are_rejected_and_reported() -> None:
    scene = ControlScene.generate()
    priors = measured_antennas(scene, np.zeros(3))
    position = priors.measurements.position
    heights = position.ellipsoidal_height.copy()
    heights[2] += 15.0
    wrong = PositionPriors(
        priors.image_indices,
        GeodeticMeasurements(
            type(position)(position.coordinates, heights),
            priors.measurements.horizontal_sigma,
            priors.measurements.vertical_sigma,
        ),
    )
    result = PositionPriorGeoreferencer().georeference(
        CameraPriors(scene.model_cameras, wrong)
    )
    np.testing.assert_array_equal(
        result.cameras.is_inlier, np.not_equal(np.arange(6), 2)
    )
    assert result.cameras.errors[2, 2] == pytest.approx(-15.0, abs=1e-3)
    statistics = result.cameras.statistics
    assert statistics is not None and statistics.count == 5
    assert statistics.total_root_mean_square < 1e-6


def test_control_points_and_camera_positions_are_fitted_together() -> None:
    scene = ControlScene.generate(is_check_point=CHECK)
    camera_priors = CameraPriors(
        scene.model_cameras,
        measured_antennas(scene, OFFSET),
        AntennaLeverArm(OFFSET),
    )
    result = ControlPointGeoreferencer().georeference_observations(
        scene.control,
        scene.model_cameras,
        scene.observations,
        scene.frame,
        camera_priors,
    )
    assert len(result.alignment.is_inlier) == 3 + 6
    cameras = result.report.cameras
    assert cameras is not None
    np.testing.assert_allclose(cameras.errors, 0.0, atol=1e-5)
    np.testing.assert_allclose(result.report.check.errors, 0.0, atol=1e-5)
    alone = ControlPointGeoreferencer().georeference_observations(
        scene.control, scene.model_cameras, scene.observations, scene.frame
    )
    assert alone.report.cameras is None


def test_camera_priors_validate_their_inputs() -> None:
    scene = ControlScene.generate()
    priors = measured_antennas(scene, np.zeros(3))
    with pytest.raises(ValueError, match="cameras"):
        _ = CameraPriors(scene.model_cameras[:3], priors)
    with pytest.raises(ValueError, match="offset"):
        _ = AntennaLeverArm(np.zeros(2))
    with pytest.raises(ValueError, match="iterations"):
        _ = AntennaLeverArm(iterations=0)
    with pytest.raises(ValueError, match="scale"):
        _ = AntennaLeverArm().antenna_points(scene.model_cameras.extrinsic, 0.0)
    jgd = CameraPriors(
        scene.model_cameras,
        PositionPriors(
            priors.image_indices,
            GeodeticMeasurements(
                priors.measurements.position,
                priors.measurements.horizontal_sigma,
                priors.measurements.vertical_sigma,
                GeodeticCrs.JGD2011,
            ),
        ),
    )
    with pytest.raises(ValueError, match="frame"):
        _ = PositionPriorGeoreferencer().georeference(jgd, scene.frame)


def test_priors_move_to_the_datum_of_the_control_points() -> None:
    scene = ControlScene.generate()
    priors = measured_antennas(scene, np.zeros(3))
    moved = priors.on(GeodeticCrs.JGD2011)
    assert moved.measurements.geodetic_crs is GeodeticCrs.JGD2011
    assert priors.on(GeodeticCrs.WGS84) is not moved
    np.testing.assert_array_equal(
        moved.measurements.position.ellipsoidal_height,
        priors.measurements.position.ellipsoidal_height,
    )
    with pytest.raises(ValueError, match="ellipsoids differ"):
        _ = priors.on(GeodeticCrs.TOKYO)
