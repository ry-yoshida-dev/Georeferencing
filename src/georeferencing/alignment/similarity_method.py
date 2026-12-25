from __future__ import annotations

from enum import Enum

from .similarity_solver import SimilaritySolver
from .similarity_solvers.closed_form import ClosedFormSimilaritySolver
from .similarity_solvers.mahalanobis import MahalanobisSimilaritySolver


class SimilarityMethod(Enum):
    """
    Which estimator fits a similarity transform to point pairs.

    Attributes
    ----------
    MAHALANOBIS : SimilarityMethod
        Maximum likelihood under the full 3×3 information of every target, by
        Gauss-Newton from the closed form. The default: exact for anisotropic and
        partial measurements such as GPS, and as fast as the closed form in practice
        (a few steps of a 7×7 system).
    CLOSED_FORM : SimilarityMethod
        Umeyama's or Horn's method with one scalar weight per pair. One pass, exact
        for isotropic accuracy.
    """

    MAHALANOBIS = "mahalanobis"
    CLOSED_FORM = "closed_form"

    @property
    def is_iterative(self) -> bool:
        """
        Whether the estimator refines its solution in several steps.

        Returns
        -------
        bool
            ``True`` only for the Mahalanobis estimator.
        """
        match self:
            case SimilarityMethod.MAHALANOBIS:
                return True
            case SimilarityMethod.CLOSED_FORM:
                return False

    def build(self) -> SimilaritySolver:
        """
        Return the estimator with its default settings.

        Returns
        -------
        SimilaritySolver
            The estimator.
        """
        match self:
            case SimilarityMethod.MAHALANOBIS:
                return MahalanobisSimilaritySolver()
            case SimilarityMethod.CLOSED_FORM:
                return ClosedFormSimilaritySolver()
