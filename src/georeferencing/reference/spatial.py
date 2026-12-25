from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import Float64Array
from geo_coordinate import (
    CoordinateReferenceSystem,
    DatumTransformation,
    GeoCoordinates,
    GeodeticCrs,
    GeodeticPosition,
    PlaneCoordinates,
    PlaneProjection,
)

from .vertical import VerticalReference


@dataclass(frozen=True, eq=False)
class SpatialReference:
    """
    A coordinate reference system for 3D world coordinates: horizontal CRS and heights.

    World coordinates are rows of three values. On a geographic CRS they are the
    latitude and longitude in degrees and the height; on a projected CRS, such as a
    zone of the Japan Plane Rectangular system or of UTM, they are the easting and
    northing in meters and the height. The height is interpreted by ``vertical``.

    Conversions to geodetic positions on another datum pass through GeoCoordinate's
    datum transformation, which shifts latitudes and longitudes only; heights are
    carried over, as PROJ's horizontal transformations between these datums do.
    Ellipsoidal heights, those given or those an orthometric height reaches on the
    datum of its geoid, are therefore carried only to a datum on the same ellipsoid
    (see `VerticalReference`): orthometric heights on the Tokyo datum convert to
    JGD2011 or WGS 84 with a geoid of JGD2011 or WGS 84, but not to the Tokyo datum.

    Heights are carried unchanged between JGD2000 and JGD2011, which share GRS80.
    In eastern Japan, where the 2011 Tohoku earthquake moved the ground by up to
    about a meter vertically, JGD2011 revised the heights of benchmarks and
    control points; heights surveyed on JGD2000 there must first be corrected
    with PatchJGD(H) of the Geospatial Information Authority of Japan, and the
    horizontal shift likewise needs its correction parameters in PROJ.

    Parameters
    ----------
    crs : CoordinateReferenceSystem
        Horizontal CRS, geographic or projected, any member of GeoCoordinate such as
        `GeodeticCrs`, `JapanPlaneRectangularZone`, `UtmZone`, or one of your own
        that satisfies the protocol.
    vertical : VerticalReference
        Meaning of the heights.

    Raises
    ------
    ValueError
        If ``crs`` is neither geographic nor projected.
    """

    crs: CoordinateReferenceSystem
    vertical: VerticalReference

    def __post_init__(self) -> None:
        """Validate the kind of CRS."""
        if not (self.crs.crs.is_geographic or self.crs.crs.is_projected):
            raise ValueError(
                f"crs must be geographic or projected, got {self.crs.crs.name}"
            )

    @property
    def is_projected(self) -> bool:
        """
        Whether coordinates are eastings and northings rather than angles.

        Returns
        -------
        bool
            ``True`` for a projected CRS.
        """
        return bool(self.crs.crs.is_projected)

    def to_geodetic(
        self, coordinates: npt.ArrayLike, geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84
    ) -> GeodeticPosition:
        """
        Convert world coordinates to geodetic positions with ellipsoidal heights.

        Parameters
        ----------
        coordinates : array_like
            World coordinates, shape (N, 3).
        geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
            Datum of the returned positions.

        Returns
        -------
        GeodeticPosition
            Latitudes, longitudes, and ellipsoidal heights on ``geodetic_crs``.

        Raises
        ------
        ValueError
            If ``coordinates`` is not a finite (N, 3) array, a place lies outside
            the geoid, or ellipsoidal heights would change ellipsoid.
        RuntimeError
            If no datum transformation of known accuracy joins the datums.
        """
        self.vertical.check_ellipsoid(self.crs.geodetic_crs, geodetic_crs)
        values = np.asarray(coordinates, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(f"coordinates must have shape (N, 3), got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("coordinates must be finite")
        located = self._places(values[:, :2], geodetic_crs)
        places = GeoCoordinates.from_degrees(
            latitude=located.latitude.degree, longitude=located.longitude.degree
        )
        return GeodeticPosition(
            coordinates=places,
            ellipsoidal_height=self.vertical.to_ellipsoidal(
                places, values[:, 2], geodetic_crs
            ),
        )

    def from_geodetic(
        self, position: GeodeticPosition, geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84
    ) -> Float64Array:
        """
        Convert geodetic positions to world coordinates.

        Parameters
        ----------
        position : GeodeticPosition
            Latitudes, longitudes, and ellipsoidal heights on ``geodetic_crs``.
        geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
            Datum of ``position``.

        Returns
        -------
        Float64Array
            World coordinates, shape (N, 3).

        Raises
        ------
        ValueError
            If a place lies outside the geoid, or ellipsoidal heights would change
            ellipsoid.
        RuntimeError
            If no datum transformation of known accuracy joins the datums.
        """
        self.vertical.check_ellipsoid(self.crs.geodetic_crs, geodetic_crs)
        coordinates = position.coordinates
        heights = self.vertical.from_ellipsoidal(
            coordinates, position.ellipsoidal_height, geodetic_crs
        )
        if self.is_projected:
            plane = PlaneProjection(self.crs, source=geodetic_crs).project(coordinates)
            return np.column_stack([plane.points, heights])
        places = DatumTransformation(geodetic_crs, self.crs.geodetic_crs).transform(
            coordinates
        )
        latitude = np.asarray(places.latitude.degree, dtype=np.float64)
        longitude = np.asarray(places.longitude.degree, dtype=np.float64)
        return np.column_stack([latitude, longitude, heights])

    def meridian_convergence(
        self, coordinates: GeoCoordinates, geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84
    ) -> Float64Array:
        """
        Return the angle from true north to the grid north of the CRS at places.

        Parameters
        ----------
        coordinates : GeoCoordinates
            Latitudes and longitudes on ``geodetic_crs``.
        geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
            Datum of ``coordinates``.

        Returns
        -------
        Float64Array
            Degrees, positive where grid north lies clockwise of true north, shape
            (N,); zero on a geographic CRS, whose north is true north.

        Raises
        ------
        RuntimeError
            If no datum transformation of known accuracy joins the datums.
        """
        if not self.is_projected:
            return np.zeros(len(coordinates))
        convergence = PlaneProjection(
            self.crs, source=geodetic_crs
        ).meridian_convergence(coordinates)
        return np.asarray(convergence.degree, dtype=np.float64)

    def _places(
        self, horizontal: Float64Array, geodetic_crs: GeodeticCrs
    ) -> GeoCoordinates:
        """Return the latitudes and longitudes of horizontal coordinates on a datum."""
        if self.is_projected:
            plane = PlaneCoordinates.from_points(horizontal, self.crs)
            return PlaneProjection(self.crs, source=geodetic_crs).unproject(plane)
        places = GeoCoordinates.from_degrees(
            latitude=horizontal[:, 0], longitude=horizontal[:, 1]
        )
        return DatumTransformation(self.crs.geodetic_crs, geodetic_crs).transform(
            places
        )
