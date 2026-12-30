import math

import numpy as np
import pytest
from array_type import Float64Array
from camera_parameter import (
    BatchCameraParameter,
    CoordinateHandedness,
    EquirectangularCameraModel,
    PixelOrigin,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from geo_coordinate import GeoCoordinate, GeodeticCrs, LocalTangentPlane
from handedness_rotation import SingleHandedRotation
from multi_view_geometry import (
    AlignmentConstraints,
    RayTriangulator,
    RobustAlignmentParameters,
    RotationConstraint,
    ScaleConstraint,
    Similarity,
    SimilarityAligner,
    SimilarityMethod,
    TriangulationMethod,
)
from rotation import RotationMatrices, RotationMatrix

from georeferencing import (
    ControlPointGeoreferencer,
    ControlPointObservations,
    ControlPoints,
    ControlPointTriangulator,
    Georeference,
    PointResiduals,
    ResidualStatistics,
)

from .control_scene import ControlScene

CHECK = np.array([False, False, False, False, False, False, True, True])


def test_exact_observations_recover_the_georeference() -> None:
    scene = ControlScene.generate(is_check_point=CHECK)
    result = ControlPointGeoreferencer().georeference_observations(
        scene.control, scene.model_cameras, scene.observations, scene.frame
    )
    np.testing.assert_array_equal(result.control_indices, np.arange(6))
    composed = result.georeference.similarity @ scene.truth.inverse
    np.testing.assert_allclose(composed.rotation, np.eye(3), atol=1e-8)
    assert composed.scale == pytest.approx(1.0, abs=1e-8)
    assert result.report.control.names == tuple(f"GCP{index}" for index in range(6))
    assert result.report.check.names == ("GCP6", "GCP7")
    np.testing.assert_allclose(result.report.control.errors, 0.0, atol=1e-5)
    np.testing.assert_allclose(result.report.check.errors, 0.0, atol=1e-5)
    assert result.triangulated is not None
    assert bool(result.triangulated.is_valid.all())
    direct = ControlPointGeoreferencer().georeference(
        scene.control,
        result.triangulated.points,
        result.triangulated.is_valid,
        scene.frame,
    )
    assert direct.triangulated is None
    model_points = scene.truth.inverse.apply(scene.local_points)
    world = result.georeference.to_world(model_points, scene.control.spatial_reference)
    np.testing.assert_allclose(world, scene.control.coordinates, atol=1e-5)


def test_survey_and_marking_noise_shows_in_check_points() -> None:
    scene = ControlScene.generate(
        survey_sigma=0.02, pixel_sigma=0.5, is_check_point=CHECK, seed=3
    )
    result = ControlPointGeoreferencer().georeference_observations(
        scene.control, scene.model_cameras, scene.observations, scene.frame
    )
    check = result.report.check.statistics
    control = result.report.control.statistics
    assert check is not None and control is not None
    assert check.count == 2 and control.count == 6
    assert 0.0 < check.total_root_mean_square < 0.15
    assert control.total_root_mean_square < 0.1


def test_robust_alignment_rejects_a_mismarked_point() -> None:
    scene = ControlScene.generate(survey_sigma=0.01, seed=4)
    pixels = scene.observations.pixels.copy()
    pixels[scene.observations.point_indices == 2] += [150.0, -90.0]
    observations = ControlPointObservations(
        scene.observations.image_indices, scene.observations.point_indices, pixels
    )
    georeferencer = ControlPointGeoreferencer(
        aligner=SimilarityAligner(robust=RobustAlignmentParameters())
    )
    result = georeferencer.georeference_observations(
        scene.control, scene.model_cameras, observations, scene.frame
    )
    np.testing.assert_array_equal(
        result.alignment.is_inlier, np.not_equal(np.arange(8), 2)
    )
    errors = np.linalg.norm(result.report.control.errors, axis=1)
    assert float(np.sum(errors[2:3])) > 1.0
    assert float(np.max(np.delete(errors, 2))) < 0.1
    np.testing.assert_array_equal(
        result.report.control.is_inlier, np.not_equal(np.arange(8), 2)
    )
    statistics = result.report.control.statistics
    assert statistics is not None
    assert statistics.count == 7
    assert statistics.maximum < 0.1


def test_triangulation_reports_undetermined_points_and_reprojection() -> None:
    scene = ControlScene.generate()
    observations = scene.observations
    keep = ~(
        np.equal(observations.point_indices, 5)
        & np.greater(observations.image_indices, 0)
    )
    keep &= np.not_equal(observations.point_indices, 6)
    sparse = ControlPointObservations(
        observations.image_indices[keep],
        observations.point_indices[keep],
        observations.pixels[keep],
    )
    for method in TriangulationMethod:
        triangulated = ControlPointTriangulator(
            RayTriangulator(method=method)
        ).triangulate(scene.model_cameras, sparse, 8)
        expected_valid = np.isin(np.arange(8), sparse.point_indices)
        expected_valid[5] = (
            int(np.count_nonzero(np.equal(sparse.point_indices, 5))) >= 2
        )
        np.testing.assert_array_equal(triangulated.is_valid, expected_valid)
        valid = triangulated.is_valid
        model_points = scene.truth.inverse.apply(scene.local_points)
        np.testing.assert_allclose(
            triangulated.points[valid],
            model_points[valid],
            atol=1e-6 * scene.truth.inverse.scale * 300.0,
        )
        is_good = valid[sparse.point_indices]
        assert float(np.nanmax(triangulated.reprojection_errors[is_good])) < 1e-6
        assert np.all(np.isnan(triangulated.reprojection_errors[~is_good]))
    with pytest.raises(ValueError, match="below"):
        _ = ControlPointTriangulator().triangulate(scene.model_cameras, observations, 3)


def test_reprojection_errors_are_taken_across_the_seam_of_a_panorama() -> None:
    intrinsic = SingleIntrinsic(
        camera_model=EquirectangularCameraModel.from_image_size(
            width=2000, height=1000
        ),
        image_size=np.array([2000, 1000]),
        pixel_origin=PixelOrigin.CORNER,
    )
    cameras = BatchCameraParameter.from_cameras(
        [
            SingleCameraParameter(
                intrinsic=intrinsic,
                extrinsic=SingleExtrinsic(
                    rotation=SingleHandedRotation(
                        rotation=RotationMatrix(value=np.eye(3)),
                        coordinate_handedness=CoordinateHandedness.RIGHT,
                    ),
                    translation=np.array([0.0, height, 0.0]),
                ),
            )
            for height in (0.0, 2.0)
        ],
        RotationMatrices,
    )
    # The point lies behind both cameras, marked on either side of the seam.
    projected = cameras.project(np.array([[0.0, 0.5, -5.0]])).pixels[:, 0]
    pixels = np.column_stack([[1999.7, 0.3], projected[:, 1]])
    triangulated = ControlPointTriangulator().triangulate(
        cameras,
        ControlPointObservations(np.array([0, 1]), np.array([0, 0]), pixels),
        1,
    )
    # The point may lie anywhere between the marks.
    assert np.sum(triangulated.reprojection_errors) == pytest.approx(0.6, abs=1e-6)


def test_errors_are_in_the_axes_of_each_point() -> None:
    scene = ControlScene.generate(is_check_point=CHECK)
    geodetic = scene.control.to_geodetic()
    far = LocalTangentPlane(
        GeoCoordinate.from_degrees(35.5, 139.5), geodetic_crs=GeodeticCrs.WGS84
    )
    local = far.to_local(geodetic)
    rotations = far.east_north_up_rotations(geodetic.coordinates)
    model = local.copy()
    model[7] += rotations[7, :, 2]  # one meter up at the point itself
    constraints = AlignmentConstraints(
        rotation=RotationConstraint.FIXED, scale=ScaleConstraint.FIXED
    )
    georeferencer = ControlPointGeoreferencer(
        aligner=SimilarityAligner(constraints=constraints)
    )
    result = georeferencer.georeference(
        scene.control, model, np.ones(8, dtype=np.bool_), far
    )
    np.testing.assert_allclose(
        result.report.check.errors, [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-6
    )


def test_invalid_model_points_are_left_out() -> None:
    scene = ControlScene.generate(is_check_point=CHECK)
    model = scene.truth.inverse.apply(scene.local_points)
    is_valid = np.ones(8, dtype=np.bool_)
    is_valid[1] = False
    model[3] = np.nan
    result = ControlPointGeoreferencer().georeference(
        scene.control, model, is_valid, scene.frame
    )
    np.testing.assert_array_equal(result.control_indices, [0, 2, 4, 5])
    assert result.report.control.names == ("GCP0", "GCP2", "GCP4", "GCP5")
    with pytest.raises(ValueError, match="shapes"):
        _ = ControlPointGeoreferencer().georeference(
            scene.control, model[:3], is_valid, scene.frame
        )


def test_statistics_summarize_errors() -> None:
    errors = np.array([[0.03, -0.04, 0.0], [-0.03, 0.04, 0.12]])
    statistics = ResidualStatistics.from_errors(errors)
    np.testing.assert_allclose(
        statistics.root_mean_square, [0.03, 0.04, math.sqrt(0.0072)]
    )
    assert statistics.horizontal_root_mean_square == pytest.approx(0.05)
    assert statistics.total_root_mean_square == pytest.approx(
        math.sqrt(0.0025 + 0.0072)
    )
    np.testing.assert_allclose(statistics.mean, [0.0, 0.0, 0.06])
    assert statistics.maximum == pytest.approx(0.13)
    assert statistics.horizontal_maximum == pytest.approx(0.05)
    assert statistics.height_count == 2
    empty = np.zeros(0, dtype=np.bool_)
    assert (
        PointResiduals(
            (), np.zeros((0, 3)), np.zeros((0, 3)), empty, empty, empty
        ).statistics
        is None
    )
    with pytest.raises(ValueError, match="shape"):
        _ = ResidualStatistics.from_errors(np.zeros((0, 3)))


def test_georeference_converts_model_coordinates() -> None:
    scene = ControlScene.generate()
    georeference = Georeference(scene.frame, scene.truth)
    model = scene.truth.inverse.apply(scene.local_points)
    np.testing.assert_allclose(
        georeference.to_local(model), scene.local_points, atol=1e-9
    )
    np.testing.assert_allclose(
        georeference.from_local(scene.local_points), model, atol=1e-9
    )
    np.testing.assert_allclose(
        georeference.to_earth_centered(model).points,
        scene.frame.local_to_earth_centered(scene.local_points).points,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        georeference.from_earth_centered(georeference.to_earth_centered(model)),
        model,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        georeference.from_geodetic(georeference.to_geodetic(model)), model, atol=1e-6
    )
    reference = scene.control.spatial_reference
    world = georeference.to_world(model, reference)
    np.testing.assert_allclose(world, scene.control.coordinates, atol=1e-6)
    np.testing.assert_allclose(
        georeference.from_world(world, reference), model, atol=1e-6
    )
    cameras = georeference.transform_camera(scene.model_cameras)
    np.testing.assert_allclose(
        cameras.project(scene.local_points).pixels,
        scene.model_cameras.project(model).pixels,
        atol=1e-6,
    )
    assert isinstance(georeference.similarity, Similarity)


def test_control_points_validate_their_inputs() -> None:
    scene = ControlScene.generate()
    control = scene.control
    with pytest.raises(ValueError, match="distinct"):
        _ = ControlPoints(
            ("A",) * 8,
            control.coordinates,
            control.spatial_reference,
            control.horizontal_sigma,
            control.vertical_sigma,
            control.is_check_point,
        )
    with pytest.raises(ValueError, match="is_check_point"):
        _ = ControlPoints(
            control.names,
            control.coordinates,
            control.spatial_reference,
            control.horizontal_sigma,
            control.vertical_sigma,
            np.zeros(2, dtype=np.bool_),
        )
    with pytest.raises(ValueError, match="pixels"):
        _ = ControlPointObservations(
            np.zeros(1, dtype=np.intp),
            np.zeros(1, dtype=np.intp),
            np.full((1, 2), np.nan),
        )


def test_statistics_leave_out_unsurveyed_heights_and_outliers() -> None:
    errors = np.array([[0.03, -0.04, 0.12], [-0.03, 0.04, np.nan], [9.0, 9.0, 9.0]])
    is_height_measured = np.array([True, False, True])
    residuals = PointResiduals(
        ("A", "B", "C"),
        errors,
        np.full((3, 3), np.nan),
        np.ones(3, dtype=np.bool_),
        is_height_measured,
        np.array([True, True, False]),
    )
    statistics = residuals.statistics
    assert statistics is not None
    assert (statistics.count, statistics.height_count) == (2, 1)
    np.testing.assert_allclose(statistics.root_mean_square, [0.03, 0.04, 0.12])
    assert statistics.horizontal_root_mean_square == pytest.approx(0.05)
    assert statistics.total_root_mean_square == pytest.approx(0.13)
    np.testing.assert_allclose(statistics.mean, [0.0, 0.0, 0.12])
    horizontal_only = ResidualStatistics.from_errors(errors[1:2], np.array([False]))
    assert horizontal_only.height_count == 0
    assert math.isnan(horizontal_only.total_root_mean_square)
    assert bool(np.isnan(horizontal_only.root_mean_square[2:]).all())
    assert horizontal_only.horizontal_root_mean_square == pytest.approx(0.05)
    with pytest.raises(ValueError, match="finite"):
        _ = ResidualStatistics.from_errors(errors[1:2])
    with pytest.raises(ValueError, match="is_height_measured"):
        _ = ResidualStatistics.from_errors(errors, np.ones(2, dtype=np.bool_))
    height_only = ResidualStatistics.from_errors(
        np.array([[np.nan, np.nan, 0.12], [0.03, -0.04, 0.0]]),
        np.array([True, True]),
        np.array([False, True]),
    )
    assert (height_only.horizontal_count, height_only.height_count) == (1, 2)
    np.testing.assert_allclose(
        height_only.root_mean_square, [0.03, 0.04, math.sqrt(0.0072)]
    )
    assert height_only.total_root_mean_square == pytest.approx(0.05)
    assert height_only.maximum == pytest.approx(0.05)


def test_reports_leave_out_heights_that_were_not_surveyed() -> None:
    scene = ControlScene.generate(is_check_point=CHECK)
    vertical_sigma = scene.control.vertical_sigma.copy()
    vertical_sigma[[1, 7]] = np.inf
    coordinates = scene.control.coordinates.copy()
    coordinates[[1, 7], 2] += 50.0  # placeholder heights
    control = ControlPoints(
        scene.control.names,
        coordinates,
        scene.control.spatial_reference,
        scene.control.horizontal_sigma,
        vertical_sigma,
        scene.control.is_check_point,
    )
    result = ControlPointGeoreferencer().georeference_observations(
        control, scene.model_cameras, scene.observations, scene.frame
    )
    np.testing.assert_array_equal(
        result.report.control.is_height_measured,
        np.not_equal(np.arange(6), 1),
    )
    assert bool(np.all(np.greater(np.abs(result.report.check.errors[1:, 2:]), 49.0)))
    check = result.report.check.statistics
    control_statistics = result.report.control.statistics
    assert check is not None and control_statistics is not None
    assert (check.count, check.height_count) == (2, 1)
    assert control_statistics.height_count == 5
    assert check.total_root_mean_square < 1e-4
    assert control_statistics.total_root_mean_square < 1e-4


def test_narrow_triangulation_angles_invalidate_points() -> None:
    scene = ControlScene.generate()
    wide = ControlPointTriangulator(minimum_triangulation_angle=0.0).triangulate(
        scene.model_cameras, scene.observations, 8
    )
    threshold = float(np.median(wide.triangulation_angles))
    gated = ControlPointTriangulator(minimum_triangulation_angle=threshold).triangulate(
        scene.model_cameras, scene.observations, 8
    )
    is_narrow = np.less(wide.triangulation_angles, threshold)
    assert bool(is_narrow.any())
    np.testing.assert_array_equal(gated.is_valid, wide.is_valid & ~is_narrow)
    assert bool(np.all(np.isnan(gated.points[is_narrow])))
    assert bool(
        np.all(
            np.isnan(
                gated.reprojection_errors[is_narrow[scene.observations.point_indices]]
            )
        )
    )
    with pytest.raises(ValueError, match="minimum_triangulation_angle"):
        _ = ControlPointTriangulator(minimum_triangulation_angle=-0.1)


@pytest.mark.parametrize(
    ("horizontal_only", "height_only"),
    [([2, 3, 4, 5], []), ([0, 1, 2], [3, 4, 5])],
)
def test_partially_surveyed_points_determine_the_georeference_jointly(
    horizontal_only: list[int], height_only: list[int]
) -> None:
    # Too few points are surveyed in 3D to fit on their own, as with points surveyed
    # horizontally only and levelling benchmarks known only in height.
    scene = ControlScene.generate(is_check_point=CHECK)
    horizontal_sigma = scene.control.horizontal_sigma.copy()
    vertical_sigma = scene.control.vertical_sigma.copy()
    coordinates = scene.control.coordinates.copy()
    vertical_sigma[horizontal_only] = np.inf
    coordinates[horizontal_only, 2] += 50.0  # placeholder heights
    horizontal_sigma[height_only] = np.inf
    coordinates[height_only, :2] += 5.0  # approximate horizontal positions
    control = ControlPoints(
        scene.control.names,
        coordinates,
        scene.control.spatial_reference,
        horizontal_sigma,
        vertical_sigma,
        scene.control.is_check_point,
    )
    model = scene.truth.inverse.apply(scene.local_points)
    for method in SimilarityMethod:
        result = ControlPointGeoreferencer(
            aligner=SimilarityAligner(estimator=method.build())
        ).georeference(control, model, np.ones(8, dtype=np.bool_), scene.frame)
        np.testing.assert_allclose(result.report.check.errors, 0.0, atol=1e-3)
        report = result.report.control
        np.testing.assert_array_equal(
            report.is_horizontal_measured, np.isfinite(horizontal_sigma[:6])
        )
        statistics = report.statistics
        assert statistics is not None
        assert statistics.horizontal_count == 6 - len(height_only)
        assert statistics.height_count == 6 - len(horizontal_only)
        assert bool(np.all(np.less(statistics.root_mean_square, 1e-3)))


def test_a_measurement_needs_some_accuracy() -> None:
    scene = ControlScene.generate()
    with pytest.raises(ValueError, match="finite horizontal_sigma or vertical_sigma"):
        _ = ControlPoints(
            scene.control.names,
            scene.control.coordinates,
            scene.control.spatial_reference,
            np.full(8, np.inf),
            np.full(8, np.inf),
            scene.control.is_check_point,
        )


def test_reports_predict_the_precision_of_each_point() -> None:
    scene = ControlScene.generate(
        survey_sigma=0.02, pixel_sigma=0.3, is_check_point=CHECK
    )
    result = ControlPointGeoreferencer().georeference_observations(
        scene.control, scene.model_cameras, scene.observations, scene.frame
    )
    check = result.report.check
    assert bool(np.all(np.isfinite(check.predicted_sigma)))
    # Six control points of 2 cm leave the transformed points a few centimeters.
    assert bool(np.all(np.less(check.predicted_sigma, 0.05)))
    assert bool(np.all(np.greater(check.predicted_sigma, 0.002)))
    triangulated = result.triangulated
    assert triangulated is not None
    first: Float64Array = triangulated.reprojection_errors[
        np.equal(scene.observations.point_indices, 0)
    ]
    np.testing.assert_allclose(
        triangulated.point_reprojection_errors[:1], [math.sqrt(np.mean(first**2))]
    )
    assert bool(np.all(np.less(triangulated.point_reprojection_errors, 1.0)))


def test_statistics_give_the_accuracy_figures_of_the_standards() -> None:
    errors = np.array([[0.03, 0.04, 0.1], [-0.03, -0.04, -0.1]])
    statistics = ResidualStatistics.from_errors(errors)
    # NSSDA's 2.4477 times the mean of the components is 1.7308 RMSEr when equal.
    assert statistics.horizontal_accuracy_95 == pytest.approx(2.4477 * 0.035)
    assert statistics.circular_error_90 == pytest.approx(2.1460 * 0.035)
    assert statistics.vertical_accuracy_95 == pytest.approx(0.196)
    assert statistics.linear_error_90 == pytest.approx(0.16449)
    equal = ResidualStatistics.from_errors(np.array([[0.05, 0.05, 0.0]]))
    assert equal.horizontal_accuracy_95 == pytest.approx(
        1.7308 * equal.horizontal_root_mean_square, rel=1e-4
    )
    elongated = ResidualStatistics.from_errors(np.array([[0.01, 0.05, 0.0]]))
    assert math.isnan(elongated.horizontal_accuracy_95)
    assert math.isnan(elongated.circular_error_90)
