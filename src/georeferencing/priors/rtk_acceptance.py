from __future__ import annotations

from enum import Enum

from image_exif_extractor import RtkAccuracy


class RtkAcceptance(Enum):
    """
    Which RTK solutions are trusted with the accuracy they report.

    A fixed solution has its carrier ambiguities resolved and is accurate to
    centimeters; a float or single-point solution may be off by decimeters to
    meters while still reporting small standard deviations, so by default only fixed
    solutions keep theirs and the others fall back to the remaining accuracy sources
    of the image.
    """

    FIXED = "fixed"
    ANY_STATUS = "any_status"

    def accepts(self, accuracy: RtkAccuracy) -> bool:
        """
        Return whether a recorded RTK accuracy is trusted.

        Parameters
        ----------
        accuracy : RtkAccuracy
            The standard deviations and solution status of one photo.

        Returns
        -------
        bool
            ``True`` when the reported standard deviations are used.
        """
        match self:
            case RtkAcceptance.FIXED:
                return accuracy.is_fixed
            case RtkAcceptance.ANY_STATUS:
                return True
