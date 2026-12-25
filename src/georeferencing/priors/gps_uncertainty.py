from __future__ import annotations

import math
from dataclasses import dataclass

from .positioning_error_convention import PositioningErrorConvention


@dataclass(frozen=True)
class GpsUncertainty:
    """
    How the accuracy of a GPS fix is derived from what its image records.

    The horizontal standard deviation (of the east and of the north component) is
    taken from the first source available: the reported positioning error under its
    convention; the dilution of precision times the user equivalent range error,
    divided by √2 since a dilution times the range error is a radial root mean square;
    or a default. The vertical one is a multiple of the horizontal one, since GNSS
    heights are typically 1.5 to 2 times less accurate.

    Parameters
    ----------
    positioning_error_convention : PositioningErrorConvention, default RADIUS_68
        Meaning of the Exif ``GPSHPositioningError``.
    range_error : float, default 5.0
        User equivalent range error in meters that multiplies the Exif ``GPSDOP``:
        about 5 m for single-frequency consumer GPS.
    default_horizontal_sigma : float, default 5.0
        Horizontal standard deviation in meters when the image records no accuracy,
        about that of a phone or a drone without RTK.
    vertical_ratio : float, default 1.5
        Vertical standard deviation per horizontal one, the typical ratio of VDOP to
        HDOP.

    Raises
    ------
    ValueError
        If a value is not positive and finite.
    """

    positioning_error_convention: PositioningErrorConvention = (
        PositioningErrorConvention.RADIUS_68
    )
    range_error: float = 5.0
    default_horizontal_sigma: float = 5.0
    vertical_ratio: float = 1.5

    def __post_init__(self) -> None:
        """Validate the values."""
        for name, value in (
            ("range_error", self.range_error),
            ("default_horizontal_sigma", self.default_horizontal_sigma),
            ("vertical_ratio", self.vertical_ratio),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be positive and finite, got {value}")

    def horizontal_sigma(
        self, positioning_error: float | None, dilution: float | None
    ) -> float:
        """
        Return the horizontal standard deviation of one fix.

        Parameters
        ----------
        positioning_error : float | None
            Reported horizontal positioning error in meters, if any.
        dilution : float | None
            Reported dilution of precision, if any.

        Returns
        -------
        float
            Standard deviation of the east and of the north component in meters.
        """
        if positioning_error is not None and positioning_error > 0.0:
            return positioning_error / self.positioning_error_convention.sigma_ratio
        if dilution is not None and dilution > 0.0:
            return dilution * self.range_error / math.sqrt(2.0)
        return self.default_horizontal_sigma

    def vertical_sigma(
        self, horizontal_sigma: float, is_height_measured: bool
    ) -> float:
        """
        Return the vertical standard deviation of one fix.

        Parameters
        ----------
        horizontal_sigma : float
            Its horizontal standard deviation in meters.
        is_height_measured : bool
            Whether the fix measured a height.

        Returns
        -------
        float
            Standard deviation of the height in meters, ``inf`` when not measured.
        """
        if not is_height_measured:
            return math.inf
        return self.vertical_ratio * horizontal_sigma
