from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from multi_view_geometry import Similarity
from rotation import RotationMatrix


@dataclass(frozen=True)
class RandomSimilarity:
    """A random similarity between a reconstruction and the world, for known answers."""

    seed: int

    @property
    def similarity(self) -> Similarity:
        generator = np.random.default_rng(self.seed)
        rotation = np.asarray(RotationMatrix.random(generator).value, dtype=np.float64)
        return Similarity(
            scale=float(generator.uniform(0.5, 20.0)),
            rotation=rotation,
            translation=generator.normal(scale=100.0, size=3),
        )
