from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array

from .residual_statistics import ResidualStatistics


@dataclass(frozen=True, eq=False)
class PointResiduals:
    """
    Errors of georeferenced points against their surveyed positions.

    Each error is the estimated minus the surveyed position, in the east, north,
    and up axes of the surveyed point itself, as photogrammetry reports list them.

    Parameters
    ----------
    names : tuple[str, ...]
        Label of each point, N entries.
    errors : Float64Array
        East, north, and up errors in meters, shape (N, 3).

    Raises
    ------
    ValueError
        If ``errors`` does not have one row per name.
    """

    names: tuple[str, ...]
    errors: Float64Array

    def __post_init__(self) -> None:
        """Validate the shape."""
        if self.errors.shape != (len(self.names), 3):
            raise ValueError(
                f"errors must have shape ({len(self.names)}, 3), got {self.errors.shape}"
            )

    @property
    def statistics(self) -> ResidualStatistics | None:
        """
        Return the summary of the errors.

        Returns
        -------
        ResidualStatistics | None
            The summary, or ``None`` when there is no point, such as when no check
            point was surveyed.
        """
        if len(self.names) == 0:
            return None
        return ResidualStatistics.from_errors(self.errors)
