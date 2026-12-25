from __future__ import annotations

from dataclasses import dataclass

import numpy.typing as npt
from array_type import Float64Array
from geo_coordinate import (
    EarthCenteredCoordinates,
    GeodeticCrs,
    GeodeticPosition,
    LocalTangentPlane,
)
from multi_view_geometry import Similarity, WorldTransformable

from .reference import SpatialReference


@dataclass(frozen=True)
class Georeference:
    """
    Placement of a reconstruction in the world: a local tangent plane and a similarity into it.

    Model coordinates, the arbitrary frame of a reconstruction, map to local
    coordinates of the frame by ``similarity``, and from there exactly to
    Earth-centred, geodetic, or any CRS coordinates.

    Parameters
    ----------
    frame : LocalTangentPlane
        The metric frame the reconstruction is aligned in; it must carry its datum.
    similarity : Similarity
        Transform from model coordinates to local coordinates of ``frame``.

    Raises
    ------
    ValueError
        If ``frame`` has no datum.
    """

    frame: LocalTangentPlane
    similarity: Similarity

    def __post_init__(self) -> None:
        """Check that the frame carries its datum."""
        _ = self.geodetic_crs

    @property
    def geodetic_crs(self) -> GeodeticCrs:
        """
        Return the datum of the geodetic positions of the frame.

        Returns
        -------
        GeodeticCrs
            The datum ``frame`` carries.

        Raises
        ------
        ValueError
            If ``frame`` has no datum.
        """
        geodetic_crs = self.frame.geodetic_crs
        if geodetic_crs is None:
            raise ValueError("the frame must carry the datum of its geodetic positions")
        return geodetic_crs

    def to_local(self, points: npt.ArrayLike) -> Float64Array:
        """
        Convert model coordinates to local coordinates.

        Parameters
        ----------
        points : array_like
            Model coordinates, shape (..., 3).

        Returns
        -------
        Float64Array
            Local coordinates in meters, shape (..., 3).
        """
        return self.similarity.apply(points)

    def from_local(self, points: npt.ArrayLike) -> Float64Array:
        """
        Convert local coordinates to model coordinates.

        Parameters
        ----------
        points : array_like
            Local coordinates in meters, shape (..., 3).

        Returns
        -------
        Float64Array
            Model coordinates, shape (..., 3).
        """
        return self.similarity.inverse.apply(points)

    def to_earth_centered(self, points: npt.ArrayLike) -> EarthCenteredCoordinates:
        """
        Convert model coordinates to Earth-centred coordinates.

        Parameters
        ----------
        points : array_like
            Model coordinates, shape (N, 3).

        Returns
        -------
        EarthCenteredCoordinates
            X, Y, and Z in meters on the ellipsoid of the frame.
        """
        return self.frame.local_to_earth_centered(self.to_local(points))

    def to_geodetic(self, points: npt.ArrayLike) -> GeodeticPosition:
        """
        Convert model coordinates to geodetic positions on the frame's datum.

        Parameters
        ----------
        points : array_like
            Model coordinates, shape (N, 3).

        Returns
        -------
        GeodeticPosition
            Latitudes, longitudes, and ellipsoidal heights.
        """
        return self.frame.from_local(self.to_local(points))

    def to_world(
        self, points: npt.ArrayLike, spatial_reference: SpatialReference
    ) -> Float64Array:
        """
        Convert model coordinates to world coordinates of a spatial reference.

        Parameters
        ----------
        points : array_like
            Model coordinates, shape (N, 3).
        spatial_reference : SpatialReference
            CRS and height reference of the result.

        Returns
        -------
        Float64Array
            World coordinates, shape (N, 3).
        """
        return spatial_reference.from_geodetic(
            self.to_geodetic(points), self.geodetic_crs
        )

    def from_earth_centered(self, points: EarthCenteredCoordinates) -> Float64Array:
        """
        Convert Earth-centred coordinates to model coordinates.

        Parameters
        ----------
        points : EarthCenteredCoordinates
            X, Y, and Z in meters on the ellipsoid of the frame.

        Returns
        -------
        Float64Array
            Model coordinates, shape (N, 3).
        """
        return self.from_local(self.frame.earth_centered_to_local(points))

    def from_geodetic(self, position: GeodeticPosition) -> Float64Array:
        """
        Convert geodetic positions on the frame's datum to model coordinates.

        Parameters
        ----------
        position : GeodeticPosition
            Latitudes, longitudes, and ellipsoidal heights.

        Returns
        -------
        Float64Array
            Model coordinates, shape (N, 3).
        """
        return self.from_local(self.frame.to_local(position))

    def from_world(
        self, coordinates: npt.ArrayLike, spatial_reference: SpatialReference
    ) -> Float64Array:
        """
        Convert world coordinates of a spatial reference to model coordinates.

        Parameters
        ----------
        coordinates : array_like
            World coordinates, shape (N, 3).
        spatial_reference : SpatialReference
            CRS and height reference of the coordinates.

        Returns
        -------
        Float64Array
            Model coordinates, shape (N, 3).
        """
        return self.from_geodetic(
            spatial_reference.to_geodetic(coordinates, self.geodetic_crs)
        )

    def transform_camera[C: WorldTransformable](self, camera: C) -> C:
        """
        Pose cameras of the reconstruction in the local frame.

        Parameters
        ----------
        camera : WorldTransformable
            Cameras or extrinsics posed in model coordinates.

        Returns
        -------
        WorldTransformable
            The same cameras posed in local coordinates.
        """
        return self.similarity.transform_camera(camera)
