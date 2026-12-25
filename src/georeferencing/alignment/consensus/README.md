# consensus

## Overview

Robust alignment by [SampleConsensus](https://github.com/ry-yoshida-dev/SampleConsensus): the similarity model, its residuals, and the settings of the consensus loop.

## Components

| Component | Description |
|---|---|
| [robust_alignment_parameters.py](robust_alignment_parameters.py) | `RobustAlignmentParameters`: evaluator, residual, threshold, sampling, and termination, and the run |
| [similarity_consensus_solver.py](similarity_consensus_solver.py) | `SimilarityConsensusSolver`: batched minimal and weighted similarity solutions with sample screening |
| [correspondence_rows.py](correspondence_rows.py) | `CorrespondenceRows`: layout of point pairs as consensus rows |
| [residual_calculators/](residual_calculators/README.md) | Euclidean and Mahalanobis residuals |
| [consensus_evaluator.py](consensus_evaluator.py) | `ConsensusEvaluator`: MAGSAC++, MSAC, RANSAC, or LMedS |
| [consensus_residual.py](consensus_residual.py) | `ConsensusResidual`: Mahalanobis or Euclidean residual |
| [consensus_sampling.py](consensus_sampling.py) | `ConsensusSampling`: uniform or PROSAC sampling |
