from __future__ import annotations

from enum import Enum


class GpsMeasureMode(Enum):
    """
    Exif ``GPSMeasureMode``: whether a fix measured the height.

    Attributes
    ----------
    TWO_DIMENSIONAL : GpsMeasureMode
        A 2D fix: latitude and longitude only; any altitude written with it is not a
        measurement.
    THREE_DIMENSIONAL : GpsMeasureMode
        A 3D fix with a measured altitude.
    """

    TWO_DIMENSIONAL = "2"
    THREE_DIMENSIONAL = "3"

    @property
    def is_height_measured(self) -> bool:
        """
        Whether the fix measured the height.

        Returns
        -------
        bool
            ``True`` only for a 3D fix.
        """
        match self:
            case GpsMeasureMode.TWO_DIMENSIONAL:
                return False
            case GpsMeasureMode.THREE_DIMENSIONAL:
                return True
