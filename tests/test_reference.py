from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from array_type import Float64Array
from geo_coordinate import (
    GeoCoordinates,
    GeodeticCrs,
    Geoid,
    GeoidModel,
    JapanPlaneRectangularZone,
    LatitudeHemisphere,
    UtmZone,
)
from pyproj import CRS, Transformer

from georeferencing import (
    ConstantGeoidUndulation,
    GridGeoidUndulation,
    HeightReference,
    SpatialReference,
    VerticalReference,
)

from .gtx_grid import GtxGrid

SUB_MILLIMETER = 1e-4
JGD2011 = GeodeticCrs.JGD2011
DEGREE_PER_METER = 1.0 / 111_000.0


@dataclass(frozen=True)
class GeocentricCrs:
    """A CRS that is neither geographic nor projected."""

    @property
    def epsg(self) -> int:
        return 4978

    @property
    def crs(self) -> CRS:
        return CRS.from_epsg(4978)

    @property
    def geodetic_crs(self) -> GeodeticCrs:
        return GeodeticCrs.WGS84


def transform(
    source: int, target: int, x: Float64Array, y: Float64Array
) -> Float64Array:
    values: tuple[Float64Array, Float64Array] = Transformer.from_crs(
        source, target, always_xy=True
    ).transform(x, y)
    return np.column_stack(values)


def test_height_reference_requires_geoid_only_when_orthometric() -> None:
    assert HeightReference.ORTHOMETRIC.is_geoid_required
    assert not HeightReference.ELLIPSOIDAL.is_geoid_required
    with pytest.raises(ValueError, match="need a geoid"):
        _ = VerticalReference(HeightReference.ORTHOMETRIC)
    with pytest.raises(ValueError, match="take no geoid"):
        _ = VerticalReference(
            HeightReference.ELLIPSOIDAL, ConstantGeoidUndulation(30.0, JGD2011)
        )
    with pytest.raises(ValueError, match="finite"):
        _ = ConstantGeoidUndulation(float("inf"), JGD2011)


def test_orthometric_heights_add_the_geoid_height() -> None:
    vertical = VerticalReference.orthometric(ConstantGeoidUndulation(36.7, JGD2011))
    places = GeoCoordinates.from_degrees(
        latitude=np.array([35.0, 35.1]), longitude=np.array([139.0, 139.1])
    )
    ellipsoidal = vertical.to_ellipsoidal(places, [10.0, 20.0], JGD2011)
    np.testing.assert_allclose(ellipsoidal, [46.7, 56.7])
    np.testing.assert_allclose(
        vertical.from_ellipsoidal(places, ellipsoidal, JGD2011), [10.0, 20.0]
    )
    # GRS80 and WGS84 heights agree; the places move to the datum of the geoid.
    np.testing.assert_allclose(
        vertical.to_ellipsoidal(places, [10.0, 20.0], GeodeticCrs.WGS84), [46.7, 56.7]
    )
    identity = VerticalReference.ellipsoidal()
    np.testing.assert_allclose(
        identity.to_ellipsoidal(places, [1.0, 2.0], GeodeticCrs.TOKYO), [1.0, 2.0]
    )
    with pytest.raises(ValueError, match="shape"):
        _ = vertical.to_ellipsoidal(places, [1.0], JGD2011)
    with pytest.raises(ValueError, match="finite"):
        _ = vertical.to_ellipsoidal(places, [1.0, np.nan], JGD2011)
    with pytest.raises(ValueError, match="ellipsoids differ"):
        _ = vertical.to_ellipsoidal(places, [1.0, 2.0], GeodeticCrs.TOKYO)


def test_grid_geoid_interpolates_and_rejects_places_outside(tmp_path: Path) -> None:
    grid = GtxGrid(34.0, 138.0, 0.25, 9, 9, 36.0, 0.8, -0.3)
    geoid = Geoid(GeoidModel.GSIGEO2011, grid.write(tmp_path / "linear.gtx"))
    undulation = GridGeoidUndulation(geoid)
    assert undulation.geodetic_crs is JGD2011
    latitude, longitude = np.array([35.13, 35.9]), np.array([139.07, 138.2])
    np.testing.assert_allclose(
        undulation.heights(
            GeoCoordinates.from_degrees(latitude=latitude, longitude=longitude)
        ),
        grid.height(latitude, longitude),
        atol=1e-5,
    )
    with pytest.raises(ValueError, match="outside"):
        _ = undulation.heights(
            GeoCoordinates.from_degrees(
                latitude=np.array([10.0]), longitude=np.array([10.0])
            )
        )


def test_projected_coordinates_match_proj() -> None:
    zone = JapanPlaneRectangularZone(9)
    reference = SpatialReference(
        zone, VerticalReference.orthometric(ConstantGeoidUndulation(36.0, JGD2011))
    )
    assert reference.is_projected
    generator = np.random.default_rng(0)
    coordinates = np.column_stack(
        [
            generator.uniform(-20_000.0, 20_000.0, (50, 2)) + [-6_000.0, -35_000.0],
            generator.uniform(0.0, 500.0, 50),
        ]
    )
    position = reference.to_geodetic(coordinates, GeodeticCrs.JGD2011)
    expected = transform(6677, 6668, coordinates[:, 0], coordinates[:, 1])
    places = np.column_stack(
        [position.coordinates.longitude.degree, position.coordinates.latitude.degree]
    )
    assert np.abs(places - expected).max() < SUB_MILLIMETER * DEGREE_PER_METER
    np.testing.assert_allclose(position.ellipsoidal_height, coordinates[:, 2] + 36.0)
    back = reference.from_geodetic(position, GeodeticCrs.JGD2011)
    assert np.abs(back - coordinates).max() < SUB_MILLIMETER


def test_projected_coordinates_on_another_datum_match_proj() -> None:
    zone = UtmZone(54, LatitudeHemisphere.NORTH)
    reference = SpatialReference(zone, VerticalReference.ellipsoidal())
    coordinates = np.array(
        [[388_000.0, 3_950_000.0, 12.0], [391_000.0, 3_948_000.0, 80.0]]
    )
    position = reference.to_geodetic(coordinates)
    expected = transform(32654, 4326, coordinates[:, 0], coordinates[:, 1])
    places = np.column_stack(
        [position.coordinates.longitude.degree, position.coordinates.latitude.degree]
    )
    assert np.abs(places - expected).max() < SUB_MILLIMETER * DEGREE_PER_METER
    assert (
        np.abs(reference.from_geodetic(position) - coordinates).max() < SUB_MILLIMETER
    )


def test_geographic_coordinates_are_latitude_longitude_height() -> None:
    reference = SpatialReference(GeodeticCrs.JGD2011, VerticalReference.ellipsoidal())
    assert not reference.is_projected
    coordinates = np.array([[35.6812, 139.7671, 40.0]])
    position = reference.to_geodetic(coordinates, GeodeticCrs.JGD2011)
    np.testing.assert_allclose(position.coordinates.latitude.degree, [35.6812])
    np.testing.assert_allclose(position.coordinates.longitude.degree, [139.7671])
    np.testing.assert_allclose(
        reference.from_geodetic(position, GeodeticCrs.JGD2011), coordinates
    )


def test_invalid_spatial_references_and_coordinates_raise() -> None:
    with pytest.raises(ValueError, match="geographic or projected"):
        _ = SpatialReference(GeocentricCrs(), VerticalReference.ellipsoidal())
    reference = SpatialReference(GeodeticCrs.WGS84, VerticalReference.ellipsoidal())
    with pytest.raises(ValueError, match="shape"):
        _ = reference.to_geodetic(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        _ = reference.to_geodetic(np.array([[0.0, 0.0, np.inf]]))


def test_ellipsoidal_heights_stay_on_their_ellipsoid() -> None:
    tokyo = SpatialReference(GeodeticCrs.TOKYO, VerticalReference.ellipsoidal())
    coordinates = np.array([[35.0, 139.0, 10.0]])
    with pytest.raises(ValueError, match="ellipsoids differ"):
        _ = tokyo.to_geodetic(coordinates)
    on_bessel = tokyo.to_geodetic(coordinates, GeodeticCrs.TOKYO)
    np.testing.assert_allclose(on_bessel.ellipsoidal_height, [10.0])
    with pytest.raises(ValueError, match="ellipsoids differ"):
        _ = tokyo.from_geodetic(on_bessel)
    jgd = SpatialReference(GeodeticCrs.JGD2011, VerticalReference.ellipsoidal())
    np.testing.assert_allclose(jgd.to_geodetic(coordinates).ellipsoidal_height, [10.0])


def test_orthometric_heights_reach_the_ellipsoid_of_their_geoid() -> None:
    # Tokyo-datum coordinates with heights above a geoid on JGD2011 (GSIGEO2011).
    tokyo = SpatialReference(
        GeodeticCrs.TOKYO,
        VerticalReference.orthometric(ConstantGeoidUndulation(36.7, JGD2011)),
    )
    coordinates = np.array([[35.68, 139.76, 10.0]])
    on_grs80 = tokyo.to_geodetic(coordinates, JGD2011)
    np.testing.assert_allclose(on_grs80.ellipsoidal_height, [46.7])
    np.testing.assert_allclose(
        tokyo.from_geodetic(on_grs80, JGD2011), coordinates, atol=1e-8
    )
    # The Bessel height of the point is about 10 m, not 46.7 m: refused, not guessed.
    with pytest.raises(ValueError, match="ellipsoids differ"):
        _ = tokyo.to_geodetic(coordinates, GeodeticCrs.TOKYO)
    with pytest.raises(ValueError, match="ellipsoids differ"):
        _ = tokyo.from_geodetic(on_grs80, GeodeticCrs.TOKYO)
    on_bessel = SpatialReference(
        GeodeticCrs.TOKYO,
        VerticalReference.orthometric(ConstantGeoidUndulation(0.08, GeodeticCrs.TOKYO)),
    )
    np.testing.assert_allclose(
        on_bessel.to_geodetic(coordinates, GeodeticCrs.TOKYO).ellipsoidal_height,
        [10.08],
    )
    with pytest.raises(ValueError, match="ellipsoids differ"):
        _ = on_bessel.to_geodetic(coordinates)
