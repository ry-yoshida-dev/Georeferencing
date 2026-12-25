from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import Float64Array
from sample_consensus import ProsacSampler, Sampler, UniformSampler


class ConsensusSampling(Enum):
    """
    Which pairs form the minimal samples of sample consensus.

    Attributes
    ----------
    UNIFORM : ConsensusSampling
        Every subset is equally likely. The default.
    PROSAC : ConsensusSampling
        PROSAC (Chum and Matas, 2005): the most accurate pairs, by their mean
        information, are sampled first, which finds a good transform sooner when
        accuracy and correctness go together.
    """

    UNIFORM = "uniform"
    PROSAC = "prosac"

    def build(self, weights: Float64Array) -> Sampler:
        """
        Return the sampler.

        Parameters
        ----------
        weights : Float64Array
            Mean information of each pair, shape (N,).

        Returns
        -------
        Sampler
            The sampler.
        """
        match self:
            case ConsensusSampling.UNIFORM:
                return UniformSampler()
            case ConsensusSampling.PROSAC:
                return ProsacSampler(ordering=np.argsort(-weights, kind="stable"))
