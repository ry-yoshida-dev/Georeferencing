from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, Float64Array


@dataclass(frozen=True, eq=False)
class TriangulatedControlPoints:
    """
    Control and check points intersected from their image observations.

    Parameters
    ----------
    points : Float64Array
        Points in the frame of the cameras, shape (N, 3), NaN where undetermined.
    is_valid : BoolArray
        Whether each point is determined by at least two valid rays at a wide enough
        angle and lies in front of them, shape (N,).
    triangulation_angles : Float64Array
        Largest angle in radians between two rays of each point, shape (N,).
    reprojection_errors : Float64Array
        Distance in pixels between each observation and its reprojected point,
        shape (O,), NaN where the point or the projection is invalid.
    point_reprojection_errors : Float64Array
        Root mean square of the valid reprojection errors of each point in pixels,
        the error of a marker as photogrammetry software lists it, shape (N,), NaN
        for a point without one.
    """

    points: Float64Array
    is_valid: BoolArray
    triangulation_angles: Float64Array
    reprojection_errors: Float64Array
    point_reprojection_errors: Float64Array
