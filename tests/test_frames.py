import numpy as np
import pytest
from geo_coordinate import (
    GeoCoordinate,
    GeoCoordinates,
    GeodeticCrs,
    GeodeticPosition,
    LocalTangentPlane,
    OriginPlacement,
)

from georeferencing import GeodeticMeasurements

from .geodetic_samples import GeodeticSamples


def test_local_positions_rotate_accuracy_per_point() -> None:
    frame = LocalTangentPlane(
        GeoCoordinate.from_degrees(35.0, 139.0), geodetic_crs=GeodeticCrs.WGS84
    )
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
    up = frame.east_north_up_rotations(far.coordinates)[1:, :, 2:]
    vertical_information = np.swapaxes(up, 1, 2) @ positions.information[1:] @ up
    np.testing.assert_allclose(vertical_information, [[[1.0 / 16.0]]])
    # One degree north, the normal tilts toward local north.
    assert np.all(np.abs(up[:, 1]) > 0.01)


def test_frame_among_measurements_is_on_their_datum() -> None:
    samples = GeodeticSamples.around(35.0, 139.0, 21, 0.001, (50.0, 60.0))
    latitude = samples.latitude.copy()
    latitude[:3] += 1.0
    outlying = GeodeticSamples(latitude, samples.longitude, samples.height)
    measurements = GeodeticMeasurements(
        outlying.position, np.ones(21), np.ones(21), GeodeticCrs.TOKYO
    )
    frame = measurements.tangent_frame(OriginPlacement.MEDIAN)
    assert frame.geodetic_crs is GeodeticCrs.TOKYO
    assert frame.ellipsoid is GeodeticCrs.TOKYO.ellipsoid
    np.testing.assert_allclose(frame.origin.latitude.degree, [35.0], atol=0.002)
    local = measurements.to_local(frame)
    np.testing.assert_allclose(
        frame.from_local(local.positions).ellipsoidal_height, samples.height
    )


def test_measurements_refuse_a_frame_on_another_datum() -> None:
    samples = GeodeticSamples.around(35.0, 139.0, 2, 0.001, (0.0, 1.0))
    measurements = GeodeticMeasurements(samples.position, np.ones(2), np.ones(2))
    origin = GeoCoordinate.from_degrees(35.0, 139.0)
    with pytest.raises(ValueError, match="JGD2011"):
        _ = measurements.to_local(
            LocalTangentPlane(origin, geodetic_crs=GeodeticCrs.JGD2011)
        )
    with pytest.raises(ValueError, match="no datum"):
        _ = measurements.to_local(LocalTangentPlane(origin))


def test_invalid_accuracy_raises() -> None:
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
