from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from geo_coordinate import (
    GeodeticCrs,
    GeodeticPosition,
    LocalTangentPlane,
    OriginPlacement,
    TangentAxes,
)

from ..frames import GeodeticMeasurements, LocalPositions
from ..reference import SpatialReference


@dataclass(frozen=True, eq=False)
class ControlPoints:
    """
    Surveyed ground points: control points that georeference, check points that verify.

    Parameters
    ----------
    names : tuple[str, ...]
        Distinct label of each point, N entries.
    coordinates : Float64Array
        World coordinates in ``spatial_reference``, shape (N, 3); components that
        were not surveyed hold an approximate value, which places the point but
        does not constrain the fit.
    spatial_reference : SpatialReference
        CRS and height reference of the coordinates.
    horizontal_sigma : Float64Array
        Positive standard deviation of the east and of the north component of each
        survey in meters, shape (N,); ``inf`` for a point known in height only, such
        as a levelling benchmark.
    vertical_sigma : Float64Array
        Positive standard deviation of each surveyed height in meters, shape (N,);
        ``inf`` for a point surveyed horizontally only.
    is_check_point : BoolArray
        Whether each point only verifies the result instead of constraining it,
        shape (N,).

    Raises
    ------
    ValueError
        If the shapes disagree, names repeat, coordinates are not finite, or a
        standard deviation is not positive, or both of a point are infinite.
    """

    names: tuple[str, ...]
    coordinates: Float64Array
    spatial_reference: SpatialReference
    horizontal_sigma: Float64Array
    vertical_sigma: Float64Array
    is_check_point: BoolArray

    def __post_init__(self) -> None:
        """Validate the shapes, names, and accuracies."""
        count = len(self.names)
        if len(set(self.names)) != count:
            raise ValueError("names must be distinct")
        if self.coordinates.shape != (count, 3) or not np.all(
            np.isfinite(self.coordinates)
        ):
            raise ValueError(
                f"coordinates must be a finite ({count}, 3) array, got shape {self.coordinates.shape}"
            )
        if self.is_check_point.shape != (count,):
            raise ValueError(
                f"is_check_point must have shape ({count},), got {self.is_check_point.shape}"
            )
        GeodeticMeasurements.validate_standard_deviations(
            self.horizontal_sigma, self.vertical_sigma, count
        )

    @property
    def count(self) -> int:
        """
        Return the number of points.

        Returns
        -------
        int
            N.
        """
        return len(self.names)

    def to_geodetic(
        self, geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84
    ) -> GeodeticPosition:
        """
        Return the geodetic positions of the points.

        Parameters
        ----------
        geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
            Datum of the result.

        Returns
        -------
        GeodeticPosition
            Latitudes, longitudes, and ellipsoidal heights.
        """
        return self.spatial_reference.to_geodetic(self.coordinates, geodetic_crs)

    def measurements(
        self, geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84
    ) -> GeodeticMeasurements:
        """
        Return the geodetic positions of the points with their survey accuracy.

        Parameters
        ----------
        geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
            Datum of the result.

        Returns
        -------
        GeodeticMeasurements
            Latitudes, longitudes, ellipsoidal heights, and standard deviations.
        """
        return GeodeticMeasurements(
            position=self.to_geodetic(geodetic_crs),
            horizontal_sigma=self.horizontal_sigma,
            vertical_sigma=self.vertical_sigma,
            geodetic_crs=geodetic_crs,
        )

    def measurements_in(self, frame: LocalTangentPlane) -> GeodeticMeasurements:
        """
        Return the geodetic positions of the points on the datum of a plane.

        Parameters
        ----------
        frame : LocalTangentPlane
            A plane that carries its datum.

        Returns
        -------
        GeodeticMeasurements
            Latitudes, longitudes, ellipsoidal heights, and standard deviations on
            the datum of ``frame``.

        Raises
        ------
        ValueError
            If the plane has no datum, so the points cannot be placed in it.
        """
        if frame.geodetic_crs is None:
            raise ValueError("the frame must carry the datum the points are placed on")
        return self.measurements(frame.geodetic_crs)

    def tangent_frame(
        self,
        placement: OriginPlacement = OriginPlacement.CENTROID,
        axes: TangentAxes = TangentAxes.EAST_NORTH_UP,
        geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84,
    ) -> LocalTangentPlane:
        """
        Return a local tangent plane centred among the points.

        Parameters
        ----------
        placement : OriginPlacement, default OriginPlacement.CENTROID
            How the origin is chosen.
        axes : TangentAxes, default TangentAxes.EAST_NORTH_UP
            Order and direction of the local axes.
        geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
            Datum of the plane.

        Returns
        -------
        LocalTangentPlane
            The plane.

        Raises
        ------
        ValueError
            If there is no point.
        """
        return self.measurements(geodetic_crs).tangent_frame(placement, axes)

    def to_local(self, frame: LocalTangentPlane) -> LocalPositions:
        """
        Express the points and their accuracy in a local tangent plane.

        Parameters
        ----------
        frame : LocalTangentPlane
            A plane that carries its datum.

        Returns
        -------
        LocalPositions
            Positions and information matrices, in the order of ``names``.

        Raises
        ------
        ValueError
            If the plane has no datum.
        """
        return self.measurements_in(frame).to_local(frame)
