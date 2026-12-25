from __future__ import annotations

from enum import Enum


class MapNorth(Enum):
    """
    North that the horizontal axes of camera attitudes point to.

    Attributes
    ----------
    GRID
        The northing axis of the map projection, which photogrammetry software
        uses for angles in a projected CRS; it turns from true north by the
        meridian convergence, up to a few degrees at the edge of a zone.
    TRUE
        Geographic north along the meridian of each camera, as GNSS and gimbals
        measure.
    """

    GRID = "grid"
    TRUE = "true"
