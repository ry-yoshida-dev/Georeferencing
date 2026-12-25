import numpy as np
import pytest
from array_type import Float64Array
from geo_coordinate import GeoCoordinates, GeodeticCrs, GeodeticPosition
from pyproj import Transformer

from georeferencing import (
    EastNorthUpBasis,
    GeodeticMeasurements,
    OriginPlacement,
    TangentAxes,
    TangentFrame,
)

from .geodetic_samples import GeodeticSamples

SUB_MILLIMETER = 1e-4


def proj_topocentric(frame: TangentFrame, samples: GeodeticSamples) -> Float64Array:
    ellipsoid = frame.geodetic_crs.ellipsoid.proj_parameters
    transformer = Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad"
        + f" +step +proj=cart {ellipsoid}"
        + f" +step +proj=topocentric {ellipsoid} +lon_0={frame.origin_longitude!r}"
        + f" +lat_0={frame.origin_latitude!r} +h_0={frame.origin_height!r}"
    )
    values: tuple[Float64Array, Float64Array, Float64Array] = transformer.transform(
        samples.longitude, samples.latitude, samples.height
    )
    return np.column_stack(values)


@pytest.mark.parametrize(
    ("latitude", "longitude"),
    [(35.68, 139.77), (-33.9, 18.4), (89.99, 10.0), (0.0, -179.99)],
)
def test_local_coordinates_match_proj_topocentric(
    latitude: float, longitude: float
) -> None:
    samples = GeodeticSamples.around(latitude, longitude, 500, 0.05, (-100.0, 3000.0))
    frame = TangentFrame(latitude, longitude, 40.0)
    expected = proj_topocentric(frame, samples)
    assert (
        np.abs(frame.from_geodetic(samples.position) - expected).max() < SUB_MILLIMETER
    )


def test_round_trip_through_geodetic_is_sub_millimeter() -> None:
    samples = GeodeticSamples.around(35.0, 135.0, 1000, 0.5, (-500.0, 10000.0))
    frame = TangentFrame(35.0, 135.0, 0.0)
    local = frame.from_geodetic(samples.position)
    back = frame.to_geodetic(local)
    assert np.abs(frame.from_geodetic(back) - local).max() < SUB_MILLIMETER
    assert np.abs(back.ellipsoidal_height - samples.height).max() < SUB_MILLIMETER


def test_earth_centered_round_trip_is_exact() -> None:
    frame = TangentFrame(51.5, -0.12, 30.0)
    points = (
        np.random.default_rng(1).normal(scale=1e4, size=(50, 3))
        + frame.origin_earth_centered
    )
    np.testing.assert_allclose(
        frame.to_earth_centered(frame.from_earth_centered(points)), points, atol=1e-8
    )


def test_origin_maps_to_zero_and_up_is_the_normal() -> None:
    frame = TangentFrame(35.0, 139.0, 100.0)
    np.testing.assert_allclose(
        frame.from_earth_centered(frame.origin_earth_centered), 0.0, atol=1e-8
    )
    above = GeodeticPosition(
        GeoCoordinates.from_degrees(
            latitude=np.array([35.0]), longitude=np.array([139.0])
        ),
        np.array([110.0]),
    )
    np.testing.assert_allclose(
        frame.from_geodetic(above), [[0.0, 0.0, 10.0]], atol=1e-6
    )


def test_north_east_down_permutes_east_north_up() -> None:
    samples = GeodeticSamples.around(35.0, 139.0, 20, 0.01, (0.0, 100.0))
    enu = TangentFrame(35.0, 139.0).from_geodetic(samples.position)
    ned = TangentFrame(35.0, 139.0, axes=TangentAxes.NORTH_EAST_DOWN).from_geodetic(
        samples.position
    )
    np.testing.assert_allclose(
        ned, np.column_stack([enu[:, 1], enu[:, 0], -enu[:, 2]]), atol=1e-9
    )
    assert np.linalg.det(
        TangentAxes.NORTH_EAST_DOWN.from_east_north_up
    ) == pytest.approx(1.0)
    np.testing.assert_allclose(TangentAxes.NORTH_EAST_DOWN.up, [0.0, 0.0, -1.0])


def test_frame_uses_the_ellipsoid_of_its_datum() -> None:
    samples = GeodeticSamples.around(35.0, 139.0, 10, 0.01, (0.0, 10.0))
    tokyo = TangentFrame(35.0, 139.0, geodetic_crs=GeodeticCrs.TOKYO)
    expected = proj_topocentric(tokyo, samples)
    assert (
        np.abs(tokyo.from_geodetic(samples.position) - expected).max() < SUB_MILLIMETER
    )


def test_east_north_up_basis_is_orthonormal_and_right_handed() -> None:
    samples = GeodeticSamples.around(0.0, 0.0, 100, 90.0, (0.0, 0.0))
    basis = EastNorthUpBasis.at(samples.latitude, samples.longitude)
    identity = np.swapaxes(basis.matrices, 1, 2) @ basis.matrices
    np.testing.assert_allclose(
        identity, np.broadcast_to(np.eye(3), identity.shape), atol=1e-12
    )
    east, north, up = (basis.matrices[:, :, axis] for axis in range(3))
    np.testing.assert_allclose(np.cross(east, north), up, atol=1e-12)
    vectors = np.random.default_rng(0).normal(size=(100, 3))
    np.testing.assert_allclose(
        basis.to_east_north_up(basis.from_east_north_up(vectors)), vectors, atol=1e-12
    )


def test_around_places_origin_and_median_resists_outliers() -> None:
    samples = GeodeticSamples.around(35.0, 139.0, 21, 0.001, (50.0, 60.0))
    latitude = samples.latitude.copy()
    latitude[:3] += 1.0
    outlying = GeodeticSamples(latitude, samples.longitude, samples.height)
    median = TangentFrame.around(outlying.position, OriginPlacement.MEDIAN)
    centroid = TangentFrame.around(outlying.position)
    assert abs(median.origin_latitude - 35.0) < 0.002
    assert abs(centroid.origin_latitude - 35.0) > 0.1
    local = centroid.from_geodetic(outlying.position)
    np.testing.assert_allclose(local.mean(axis=0), 0.0, atol=1e-6)


def test_local_positions_rotate_accuracy_per_point() -> None:
    frame = TangentFrame(35.0, 139.0)
    far = GeodeticPosition(
        GeoCoordinates.from_degrees(
            latitude=np.array([35.0, 36.0]), longitude=np.array([139.0, 139.0])
        ),
        np.zeros(2),
    )
    positions = GeodeticMeasurements(
        far, np.array([2.0, 2.0]), np.array([np.inf, 4.0])
    ).to_local(frame)
    np.testing.assert_allclose(
        positions.information[:1], [np.diag([0.25, 0.25, 0.0])], atol=1e-15
    )
    up = frame.east_north_up_rotations(far)[1:, :, 2:]
    vertical_information = np.swapaxes(up, 1, 2) @ positions.information[1:] @ up
    np.testing.assert_allclose(vertical_information, [[[1.0 / 16.0]]])
    # One degree north, the normal tilts toward local north.
    assert np.all(np.abs(up[:, 1]) > 0.01)


@pytest.mark.parametrize(
    ("latitude", "longitude", "height"),
    [(91.0, 0.0, 0.0), (0.0, 181.0, 0.0), (0.0, 0.0, float("nan"))],
)
def test_invalid_origin_raises(
    latitude: float, longitude: float, height: float
) -> None:
    with pytest.raises(ValueError):
        _ = TangentFrame(latitude, longitude, height)


def test_invalid_accuracy_raises() -> None:
    frame = TangentFrame(0.0, 0.0)
    position = GeodeticPosition(
        GeoCoordinates.from_degrees(
            latitude=np.array([0.0]), longitude=np.array([0.0])
        ),
        np.zeros(1),
    )
    with pytest.raises(ValueError, match="horizontal_sigma"):
        _ = GeodeticMeasurements(position, np.array([0.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="shape"):
        _ = GeodeticMeasurements(position, np.array([1.0, 1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="vertical_sigma"):
        _ = GeodeticMeasurements(position, np.array([1.0]), np.array([np.nan]))
    with pytest.raises(ValueError, match="shape"):
        _ = frame.from_earth_centered(np.zeros((2, 2)))
