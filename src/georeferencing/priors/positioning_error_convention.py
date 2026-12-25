from __future__ import annotations

import math
from enum import Enum


class PositioningErrorConvention(Enum):
    """
    What a reported horizontal positioning error means statistically.

    Receivers and phones report one horizontal error in meters, but they mean
    different statistics of the same circular Gaussian error. Each convention
    converts the report to the standard deviation of the east and of the north
    component: a radius containing probability p is ``σ · sqrt(-2 ln(1 - p))``.

    Attributes
    ----------
    RADIUS_68 : PositioningErrorConvention
        Radius of 68 % confidence, as Android's ``Location.getAccuracy`` defines it
        and Apple's ``horizontalAccuracy`` is commonly read; phones write it to the
        Exif tag ``GPSHPositioningError``. The default.
    ONE_SIGMA : PositioningErrorConvention
        The standard deviation of each horizontal component itself.
    DISTANCE_ROOT_MEAN_SQUARE : PositioningErrorConvention
        DRMS, the root mean square of the horizontal error, ``σ·√2``.
    CIRCULAR_ERROR_PROBABLE : PositioningErrorConvention
        CEP, the radius of 50 % confidence.
    RADIUS_95 : PositioningErrorConvention
        Radius of 95 % confidence, common in receiver specifications.
    """

    RADIUS_68 = "radius_68"
    ONE_SIGMA = "one_sigma"
    DISTANCE_ROOT_MEAN_SQUARE = "distance_root_mean_square"
    CIRCULAR_ERROR_PROBABLE = "circular_error_probable"
    RADIUS_95 = "radius_95"

    @property
    def sigma_ratio(self) -> float:
        """
        Return the reported error per standard deviation of one horizontal component.

        Returns
        -------
        float
            Factor ``k`` with ``σ = reported / k``.
        """
        match self:
            case PositioningErrorConvention.RADIUS_68:
                return math.sqrt(-2.0 * math.log(1.0 - 0.68))
            case PositioningErrorConvention.ONE_SIGMA:
                return 1.0
            case PositioningErrorConvention.DISTANCE_ROOT_MEAN_SQUARE:
                return math.sqrt(2.0)
            case PositioningErrorConvention.CIRCULAR_ERROR_PROBABLE:
                return math.sqrt(2.0 * math.log(2.0))
            case PositioningErrorConvention.RADIUS_95:
                return math.sqrt(-2.0 * math.log(1.0 - 0.95))
