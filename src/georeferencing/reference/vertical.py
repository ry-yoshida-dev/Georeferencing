from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import Float64Array
from geo_coordinate import DatumTransformation, Ellipsoid, GeoCoordinates, GeodeticCrs

from .geoid_undulation import GeoidUndulation
from .height import HeightReference

# Ellipsoids whose heights agree to below a millimeter.
_GEOCENTRIC_ELLIPSOIDS = frozenset({Ellipsoid.GRS80, Ellipsoid.WGS84})


@dataclass(frozen=True, eq=False)
class VerticalReference:
    """
    What a height means, and how it relates to the ellipsoid.

    Heights are never guessed: an orthometric height comes with the geoid model that
    turns it into an ellipsoidal height, and an ellipsoidal height comes without one.

    An ellipsoidal height belongs to one ellipsoid: that of the datum of its
    latitudes and longitudes, or, for an orthometric height, that of the datum of
    its geoid. GeoCoordinate transforms datums horizontally only, so heights are
    carried to another datum only on the same ellipsoid, GRS80 and WGS84 counting
    as one (they differ by less than a millimeter in height); between others, such
    as the Bessel ellipsoid of the Tokyo datum and GRS80, they differ by tens of
    meters and the conversion is refused.

    Parameters
    ----------
    height_reference : HeightReference
        Surface the heights are measured from.
    geoid : GeoidUndulation | None, default None
        Geoid heights for orthometric heights; ``None`` for ellipsoidal heights.

    Raises
    ------
    ValueError
        If orthometric heights lack a geoid, or ellipsoidal heights have one.
    """

    height_reference: HeightReference
    geoid: GeoidUndulation | None = None

    def __post_init__(self) -> None:
        """Validate that a geoid is given exactly when it is needed."""
        if self.height_reference.is_geoid_required and self.geoid is None:
            raise ValueError("orthometric heights need a geoid")
        if not self.height_reference.is_geoid_required and self.geoid is not None:
            raise ValueError("ellipsoidal heights take no geoid")

    @classmethod
    def ellipsoidal(cls) -> VerticalReference:
        """
        Return the reference of heights above the ellipsoid.

        Returns
        -------
        VerticalReference
            Ellipsoidal heights.
        """
        return cls(HeightReference.ELLIPSOIDAL)

    @classmethod
    def orthometric(cls, geoid: GeoidUndulation) -> VerticalReference:
        """
        Return the reference of heights above a geoid.

        Parameters
        ----------
        geoid : GeoidUndulation
            Geoid heights above the ellipsoid.

        Returns
        -------
        VerticalReference
            Orthometric heights.
        """
        return cls(HeightReference.ORTHOMETRIC, geoid)

    def height_datum(self, horizontal_crs: GeodeticCrs) -> GeodeticCrs:
        """
        Return the datum on whose ellipsoid the heights become ellipsoidal heights.

        Parameters
        ----------
        horizontal_crs : GeodeticCrs
            Datum of the latitudes and longitudes that go with the heights.

        Returns
        -------
        GeodeticCrs
            The datum of the geoid for orthometric heights, else ``horizontal_crs``.
        """
        if self.geoid is None:
            return horizontal_crs
        return self.geoid.geodetic_crs

    def check_ellipsoid(
        self, horizontal_crs: GeodeticCrs, geodetic_crs: GeodeticCrs
    ) -> None:
        """
        Refuse to carry the heights to the ellipsoid of another datum.

        Parameters
        ----------
        horizontal_crs : GeodeticCrs
            Datum of the latitudes and longitudes that go with the heights.
        geodetic_crs : GeodeticCrs
            Datum whose ellipsoidal heights are wanted.

        Raises
        ------
        ValueError
            If the ellipsoid of the heights differs from that of ``geodetic_crs``.
        """
        source = self.height_datum(horizontal_crs)
        ellipsoids = {source.ellipsoid, geodetic_crs.ellipsoid}
        if len(ellipsoids - _GEOCENTRIC_ELLIPSOIDS) > 0 and len(ellipsoids) > 1:
            kind = "ellipsoidal" if self.geoid is None else "geoid"
            raise ValueError(
                f"{kind} heights on {source.name} cannot be carried to "
                + f"{geodetic_crs.name}, whose ellipsoids differ; datums are "
                + "transformed horizontally only"
            )

    def to_ellipsoidal(
        self,
        coordinates: GeoCoordinates,
        heights: npt.ArrayLike,
        geodetic_crs: GeodeticCrs,
    ) -> Float64Array:
        """
        Convert heights of this reference to ellipsoidal heights.

        Parameters
        ----------
        coordinates : GeoCoordinates
            Latitudes and longitudes on ``geodetic_crs``, N places.
        heights : array_like
            Heights in meters, shape (N,).
        geodetic_crs : GeodeticCrs
            Datum of ``coordinates`` and of the returned heights.

        Returns
        -------
        Float64Array
            Heights above the ellipsoid of ``geodetic_crs`` in meters, shape (N,).

        Raises
        ------
        ValueError
            If ``heights`` is misshapen or not finite, a place lies outside the
            geoid, or the geoid is on another ellipsoid.
        RuntimeError
            If no datum transformation of known accuracy joins the datums.
        """
        values = self._heights(coordinates, heights)
        return values + self._geoid_heights(coordinates, geodetic_crs)

    def from_ellipsoidal(
        self,
        coordinates: GeoCoordinates,
        heights: npt.ArrayLike,
        geodetic_crs: GeodeticCrs,
    ) -> Float64Array:
        """
        Convert ellipsoidal heights to heights of this reference.

        Parameters
        ----------
        coordinates : GeoCoordinates
            Latitudes and longitudes on ``geodetic_crs``, N places.
        heights : array_like
            Heights above the ellipsoid of ``geodetic_crs`` in meters, shape (N,).
        geodetic_crs : GeodeticCrs
            Datum of ``coordinates`` and ``heights``.

        Returns
        -------
        Float64Array
            Heights of this reference in meters, shape (N,).

        Raises
        ------
        ValueError
            If ``heights`` is misshapen or not finite, a place lies outside the
            geoid, or the geoid is on another ellipsoid.
        RuntimeError
            If no datum transformation of known accuracy joins the datums.
        """
        values = self._heights(coordinates, heights)
        return values - self._geoid_heights(coordinates, geodetic_crs)

    def _geoid_heights(
        self, coordinates: GeoCoordinates, geodetic_crs: GeodeticCrs
    ) -> Float64Array:
        """Return the geoid heights at places on a datum, zero for ellipsoidal heights."""
        if self.geoid is None:
            return np.zeros(len(coordinates))
        self.check_ellipsoid(geodetic_crs, geodetic_crs)
        places = coordinates
        if self.geoid.geodetic_crs is not geodetic_crs:
            places = DatumTransformation(
                geodetic_crs, self.geoid.geodetic_crs
            ).transform(coordinates)
        return self.geoid.heights(places)

    @staticmethod
    def _heights(coordinates: GeoCoordinates, heights: npt.ArrayLike) -> Float64Array:
        """Validate one finite height per place."""
        values = np.asarray(heights, dtype=np.float64)
        if values.shape != (len(coordinates),):
            raise ValueError(
                f"heights must have shape ({len(coordinates)},), got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("heights must be finite")
        return values
