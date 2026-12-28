import math

import numpy as np
import pytest
from geo_coordinate import (
    GeoCoordinate,
    GeoCoordinates,
    GeodeticCrs,
    GeodeticPosition,
    LocalTangentPlane,
)
from multi_view_geometry import SimilarityAligner, SimilarityMethod

from georeferencing import (
    ConstantGeoidUndulation,
    ExifPositionReader,
    GeodeticMeasurements,
    GpsMeasureMode,
    GpsUncertaintyEstimator,
    PositioningErrorConvention,
    PositionPriors,
    RtkAcceptance,
    VerticalReference,
)

from .exif_images import ExifImage
from .random_similarity import RandomSimilarity

GEOID = VerticalReference.orthometric(
    ConstantGeoidUndulation(36.7, GeodeticCrs.JGD2011)
)


def test_conventions_convert_radii_to_standard_deviations() -> None:
    assert PositioningErrorConvention.ONE_SIGMA.sigma_ratio == 1.0
    assert (
        PositioningErrorConvention.DISTANCE_ROOT_MEAN_SQUARE.sigma_ratio
        == pytest.approx(math.sqrt(2.0))
    )
    assert (
        PositioningErrorConvention.CIRCULAR_ERROR_PROBABLE.sigma_ratio
        == pytest.approx(1.17741, abs=1e-5)
    )
    assert PositioningErrorConvention.RADIUS_68.sigma_ratio == pytest.approx(
        1.50959, abs=1e-5
    )
    assert PositioningErrorConvention.RADIUS_95.sigma_ratio == pytest.approx(
        2.44775, abs=1e-5
    )
    samples = np.random.default_rng(0).normal(size=(200_000, 2))
    radius = PositioningErrorConvention.RADIUS_95.sigma_ratio
    assert float(
        np.mean(np.hypot(samples[:, 0], samples[:, 1]) < radius)
    ) == pytest.approx(0.95, abs=0.005)


def test_uncertainty_prefers_reported_error_then_dilution() -> None:
    estimator = GpsUncertaintyEstimator()
    assert estimator.horizontal_sigma(3.0, 2.0) == pytest.approx(
        3.0 / 1.50959, abs=1e-4
    )
    assert estimator.horizontal_sigma(None, 2.0) == pytest.approx(10.0 / math.sqrt(2.0))
    assert estimator.horizontal_sigma(0.0, None) == 5.0
    assert estimator.vertical_sigma(2.0, True) == 3.0
    assert estimator.vertical_sigma(2.0, False) == math.inf
    assert GpsMeasureMode.THREE_DIMENSIONAL.is_height_measured
    with pytest.raises(ValueError, match="range_error"):
        _ = GpsUncertaintyEstimator(range_error=0.0)


def test_reader_converts_tags_to_priors() -> None:
    images = [
        ExifImage(35.6812, 139.7671, 12.5, positioning_error=4.5, measure_mode="3"),
        ExifImage(35.6813, 139.7672, 14.5, dilution=1.4),
        ExifImage(None, None, 10.0),
        ExifImage(35.6814, 139.7673, 99.0, measure_mode="2"),
        ExifImage(-33.9, -18.4),
    ]
    priors = ExifPositionReader(GEOID).read([image.metadata() for image in images])
    np.testing.assert_array_equal(priors.image_indices, [0, 1, 3, 4])
    np.testing.assert_allclose(
        priors.measurements.position.coordinates.latitude.degree,
        [35.6812, 35.6813, 35.6814, -33.9],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        priors.measurements.position.coordinates.longitude.degree,
        [139.7671, 139.7672, 139.7673, -18.4],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        priors.measurements.horizontal_sigma,
        [4.5 / 1.50959, 7.0 / math.sqrt(2.0), 5.0, 5.0],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        priors.measurements.vertical_sigma[:2],
        1.5 * priors.measurements.horizontal_sigma[:2],
    )
    assert np.all(np.isinf(priors.measurements.vertical_sigma[2:]))
    np.testing.assert_allclose(
        priors.measurements.position.ellipsoidal_height, [49.2, 51.2, 50.2, 50.2]
    )
    assert priors.measurements.geodetic_crs is GeodeticCrs.WGS84


def test_reader_without_any_position() -> None:
    priors = ExifPositionReader(VerticalReference.ellipsoidal()).read(
        [ExifImage(None, None).metadata()]
    )
    assert priors.count == 0
    with pytest.raises(ValueError, match="at least one"):
        _ = priors.tangent_frame()


def test_reader_drops_the_height_of_an_unknown_measure_mode() -> None:
    priors = ExifPositionReader(GEOID).read(
        [
            ExifImage(35.0, 139.0, 1.0, measure_mode="9").metadata(),
            ExifImage(35.0, 139.0, 1.0, measure_mode=" 3 ").metadata(),
        ]
    )
    assert priors.count == 2
    np.testing.assert_array_equal(priors.measurements.is_height_measured, [False, True])
    assert GpsMeasureMode.from_text("9") is None


def test_gps_priors_georeference_a_reconstruction() -> None:
    generator = np.random.default_rng(1)
    frame = LocalTangentPlane(
        GeoCoordinate.from_degrees(35.68, 139.77), 40.0, geodetic_crs=GeodeticCrs.WGS84
    )
    centers = np.column_stack(
        [generator.uniform(-200.0, 200.0, (40, 2)), generator.uniform(80.0, 120.0, 40)]
    )
    position = frame.from_local(centers)
    horizontal = generator.uniform(1.0, 4.0, 40)
    vertical = 1.5 * horizontal
    vertical[::5] = np.inf
    rotations = frame.east_north_up_rotations(position.coordinates)
    noise_enu = generator.normal(size=(40, 3)) * np.column_stack(
        [horizontal, horizontal, np.where(np.isinf(vertical), 0.0, vertical)]
    )
    noise_enu[::5, 2] = 300.0  # unmeasured heights are meaningless
    noisy = frame.from_local(
        centers + (rotations @ noise_enu[:, :, np.newaxis])[:, :, 0]
    )
    priors = PositionPriors(
        np.arange(40), GeodeticMeasurements(noisy, horizontal, vertical)
    )
    truth = RandomSimilarity(2).similarity
    model_centers = truth.inverse.apply(centers)
    local = priors.to_local(priors.tangent_frame())
    estimate_frame = priors.tangent_frame()
    correspondences = local.paired_with(model_centers)
    truth_points = frame.local_to_earth_centered(centers).points
    errors = estimate_frame.local_to_earth_centered(
        SimilarityAligner().align(correspondences).similarity.apply(model_centers)
    ).points
    # The noise of 40 fixes of 1 to 4 m leaves about 1.5 m; the bogus heights none,
    # in the closed form too, which gives them no weight.
    assert float(np.linalg.norm(errors - truth_points)) / math.sqrt(40.0) < 2.5
    closed_form = SimilarityAligner(
        estimator=SimilarityMethod.CLOSED_FORM.build()
    ).align(correspondences)
    errors = estimate_frame.local_to_earth_centered(
        closed_form.similarity.apply(model_centers)
    ).points
    assert float(np.linalg.norm(errors - truth_points)) / math.sqrt(40.0) < 2.5


def test_priors_validate_their_inputs() -> None:
    position = GeodeticPosition(
        GeoCoordinates.from_degrees(
            latitude=np.array([35.0, 35.1]), longitude=np.array([139.0, 139.1])
        ),
        np.zeros(2),
    )
    measurements = GeodeticMeasurements(position, np.ones(2), np.ones(2))
    with pytest.raises(ValueError, match="distinct"):
        _ = PositionPriors(np.array([1, 1]), measurements)
    with pytest.raises(ValueError, match="shape"):
        _ = PositionPriors(np.array([0, 1, 2]), measurements)
    with pytest.raises(ValueError, match="horizontal_sigma"):
        _ = GeodeticMeasurements(position, np.array([1.0, -1.0]), np.ones(2))
    priors = PositionPriors(np.array([0, 1]), measurements)
    with pytest.raises(ValueError, match="frame"):
        _ = priors.to_local(
            LocalTangentPlane(
                GeoCoordinate.from_degrees(35.0, 139.0),
                geodetic_crs=GeodeticCrs.JGD2011,
            )
        )


def test_reader_drops_null_island_unless_asked_not_to() -> None:
    metadata = [
        ExifImage(0.0, 0.0, 10.0).metadata(),
        ExifImage(0.0, 0.5, 10.0).metadata(),
    ]
    reader = ExifPositionReader(VerticalReference.ellipsoidal())
    np.testing.assert_array_equal(reader.read(metadata).image_indices, [1])
    keeping = ExifPositionReader(
        VerticalReference.ellipsoidal(), is_null_island_dropped=False
    )
    np.testing.assert_array_equal(keeping.read(metadata).image_indices, [0, 1])


def test_reader_without_any_altitude_leaves_heights_free() -> None:
    images = [ExifImage(35.0 + 0.001 * index, 139.0) for index in range(4)]
    priors = ExifPositionReader(VerticalReference.ellipsoidal()).read(
        [image.metadata() for image in images]
    )
    assert priors.count == 4
    assert not bool(priors.measurements.is_height_measured.any())
    local = priors.to_local(priors.tangent_frame())
    assert bool(np.all(np.isfinite(local.positions)))


def test_reader_refuses_a_geoid_on_another_ellipsoid() -> None:
    with pytest.raises(ValueError, match="ellipsoids differ"):
        _ = ExifPositionReader(GEOID, geodetic_crs=GeodeticCrs.TOKYO)


def test_rtk_records_give_the_accuracy_of_fixed_solutions() -> None:
    images = [
        ExifImage(35.0, 139.0, 50.0, positioning_error=3.0, rtk=(0.03, 0.04, 0.05, 50)),
        ExifImage(
            35.0, 139.001, 50.0, positioning_error=3.0, rtk=(0.03, 0.04, 0.05, 34)
        ),
        ExifImage(35.0, 139.002, 50.0, rtk=(0.001, 0.001, 0.002, 50)),
    ]
    metadata = [image.metadata() for image in images]
    measurements = ExifPositionReader(GEOID).read(metadata).measurements
    reported = 3.0 / PositioningErrorConvention.RADIUS_68.sigma_ratio
    np.testing.assert_allclose(
        measurements.horizontal_sigma, [math.sqrt(0.00125), reported, 0.01]
    )
    np.testing.assert_allclose(
        measurements.vertical_sigma, [0.05, 1.5 * reported, 0.01]
    )
    trusting = ExifPositionReader(
        GEOID, GpsUncertaintyEstimator(rtk_acceptance=RtkAcceptance.ANY_STATUS)
    ).read(metadata)
    np.testing.assert_allclose(
        trusting.measurements.horizontal_sigma[1:2], [math.sqrt(0.00125)]
    )
    with pytest.raises(ValueError, match="rtk_sigma_floor"):
        _ = GpsUncertaintyEstimator(rtk_sigma_floor=0.0)


def test_reader_checks_the_recorded_map_datum() -> None:
    tokyo = [ExifImage(35.0, 139.0, 50.0, map_datum="TOKYO").metadata()]
    with pytest.raises(ValueError, match="Tokyo Datum"):
        _ = ExifPositionReader(GEOID).read(tokyo)
    unchecked = ExifPositionReader(GEOID, is_map_datum_checked=False).read(tokyo)
    assert unchecked.count == 1
    known = [
        ExifImage(35.0, 139.0, 50.0, map_datum="WGS-84").metadata(),
        ExifImage(35.0, 139.0, 50.0, map_datum="local survey").metadata(),
    ]
    assert ExifPositionReader(GEOID).read(known).count == 2
    jgd = [ExifImage(35.0, 139.0, 50.0, map_datum="JGD2011").metadata()]
    reader = ExifPositionReader(GEOID, geodetic_crs=GeodeticCrs.JGD2011)
    assert reader.read(jgd).measurements.geodetic_crs is GeodeticCrs.JGD2011
