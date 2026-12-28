from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from image_exif_extractor import RtkAccuracy

from .positioning_error_convention import PositioningErrorConvention
from .rtk_acceptance import RtkAcceptance


@dataclass(frozen=True)
class GpsUncertaintyEstimator:
    """
    Estimate the accuracy of a GPS fix from what its image records.

    The standard deviations come from the first source available. The RTK
    accuracy DJI drones record in XMP gives the north, east, and height standard
    deviations of the photo; the horizontal one is their quadratic mean, which keeps
    the total horizontal variance. Otherwise the horizontal standard deviation (of
    the east and of the north component) is the reported positioning error under its
    convention; the dilution of precision times the user equivalent range error,
    divided by √2 since a dilution times the range error is a radial root mean
    square; or a default, and the vertical one is a multiple of it, since GNSS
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
    rtk_acceptance : RtkAcceptance, default RtkAcceptance.FIXED
        Which RTK solutions keep the accuracy they report.
    rtk_sigma_floor : float, default 0.01
        Smallest RTK standard deviation in meters: receivers report the internal
        precision of a solution, which understates its error below about a
        centimeter.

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
    rtk_acceptance: RtkAcceptance = RtkAcceptance.FIXED
    rtk_sigma_floor: float = 0.01

    def __post_init__(self) -> None:
        """Validate the values."""
        for name, value in (
            ("range_error", self.range_error),
            ("default_horizontal_sigma", self.default_horizontal_sigma),
            ("vertical_ratio", self.vertical_ratio),
            ("rtk_sigma_floor", self.rtk_sigma_floor),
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

    def standard_deviations(
        self,
        positioning_error: float | None,
        dilution: float | None,
        rtk_accuracy: RtkAccuracy | None,
        is_height_measured: bool,
    ) -> tuple[float, float]:
        """
        Return the horizontal and vertical standard deviations of one fix.

        Parameters
        ----------
        positioning_error : float | None
            Reported horizontal positioning error in meters, if any.
        dilution : float | None
            Reported dilution of precision, if any.
        rtk_accuracy : RtkAccuracy | None
            Recorded RTK standard deviations and solution status, if any.
        is_height_measured : bool
            Whether the fix measured a height.

        Returns
        -------
        tuple[float, float]
            Standard deviation of the east and of the north component, and of the
            height, in meters; the latter ``inf`` when no height was measured.
        """
        if rtk_accuracy is not None and self.rtk_acceptance.accepts(rtk_accuracy):
            north, east, height = (
                float(np.asarray(sigma.meter, dtype=np.float64).reshape(()))
                for sigma in (
                    rtk_accuracy.north_sigma,
                    rtk_accuracy.east_sigma,
                    rtk_accuracy.height_sigma,
                )
            )
            horizontal = max(
                math.sqrt(0.5 * (north**2 + east**2)), self.rtk_sigma_floor
            )
            vertical = max(height, self.rtk_sigma_floor)
            return horizontal, vertical if is_height_measured else math.inf
        horizontal = self.horizontal_sigma(positioning_error, dilution)
        return horizontal, self.vertical_sigma(horizontal, is_height_measured)
