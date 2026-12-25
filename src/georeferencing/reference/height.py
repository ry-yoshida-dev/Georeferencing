from __future__ import annotations

from enum import Enum


class HeightReference(Enum):
    """
    Surface that heights are measured from.

    Attributes
    ----------
    ELLIPSOIDAL : HeightReference
        Height above the reference ellipsoid along its normal, as GNSS receivers and
        Earth-centred coordinates give it.
    ORTHOMETRIC : HeightReference
        Height above the geoid, mean sea level, as levelling, maps, and the Exif
        ``GPSAltitude`` tag give it. Converting it to an ellipsoidal height needs
        the geoid height of a geoid model, which differs from the ellipsoid by up to
        about 100 m worldwide and by 30 to 40 m in Japan.
    """

    ELLIPSOIDAL = "ellipsoidal"
    ORTHOMETRIC = "orthometric"

    @property
    def is_geoid_required(self) -> bool:
        """
        Whether converting heights to the ellipsoid needs a geoid model.

        Returns
        -------
        bool
            ``True`` only for orthometric heights.
        """
        match self:
            case HeightReference.ELLIPSOIDAL:
                return False
            case HeightReference.ORTHOMETRIC:
                return True
