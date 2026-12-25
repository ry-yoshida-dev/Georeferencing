from __future__ import annotations

from dataclasses import dataclass

import numpy.typing as npt
from array_type import Float64Array
from geo_coordinate import GeodeticPosition

from .alignment import Similarity, WorldTransformable
from .frames import TangentFrame
from .reference import SpatialReference


@dataclass(frozen=True)
class Georeference:
    """
    Placement of a reconstruction in the world: a tangent frame and a similarity into it.

    Model coordinates, the arbitrary frame of a reconstruction, map to local
    coordinates of the frame by ``similarity``, and from there exactly to
    Earth-centred, geodetic, or any CRS coordinates.

    Parameters
    ----------
    frame : TangentFrame
        The metric frame the reconstruction is aligned in.
    similarity : Similarity
        Transform from model coordinates to local coordinates of ``frame``.
    """

    frame: TangentFrame
    similarity: Similarity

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

    def to_earth_centered(self, points: npt.ArrayLike) -> Float64Array:
        """
        Convert model coordinates to Earth-centred coordinates.

        Parameters
        ----------
        points : array_like
            Model coordinates, shape (..., 3).

        Returns
        -------
        Float64Array
            X, Y, and Z in meters, shape (..., 3).
        """
        return self.frame.to_earth_centered(self.to_local(points))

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
        return self.frame.to_geodetic(self.to_local(points))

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
            self.to_geodetic(points), self.frame.geodetic_crs
        )

    def from_earth_centered(self, points: npt.ArrayLike) -> Float64Array:
        """
        Convert Earth-centred coordinates to model coordinates.

        Parameters
        ----------
        points : array_like
            X, Y, and Z in meters, shape (..., 3).

        Returns
        -------
        Float64Array
            Model coordinates, shape (..., 3).
        """
        return self.from_local(self.frame.from_earth_centered(points))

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
        return self.from_local(self.frame.from_geodetic(position))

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
            spatial_reference.to_geodetic(coordinates, self.frame.geodetic_crs)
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
