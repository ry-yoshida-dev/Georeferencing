# alignment

## Overview

Similarity transforms between point sets, such as a reconstruction and measured world positions: closed-form and maximum-likelihood estimators under rotation and scale constraints.

## Components

| Component | Description |
|---|---|
| [similarity.py](similarity.py) | `Similarity`: scale, rotation, and translation, applied to points and cameras |
| [similarities.py](similarities.py) | `Similarities`: a batch of transforms as rows of parameters |
| [point_correspondences.py](point_correspondences.py) | `PointCorrespondences`: source points and measured targets with information matrices |
| [rotation_constraint.py](rotation_constraint.py) | `RotationConstraint`: free, vertical-axis, or fixed rotation |
| [scale_constraint.py](scale_constraint.py) | `ScaleConstraint`: free or fixed scale |
| [constraints.py](constraints.py) | `AlignmentConstraints`: the constraints with their fixed values and minimal sample size |
| [scale_estimator.py](scale_estimator.py) | `ScaleEstimator`: Umeyama's least-squares or Horn's symmetric scale |
| [similarity_solver.py](similarity_solver.py) | `SimilaritySolver`: interface of estimators from all pairs |
| [similarity_solvers/](similarity_solvers/README.md) | Closed-form and Mahalanobis estimators |
| [similarity_linearization.py](similarity_linearization.py) | `SimilarityLinearization`: Jacobians, normal equations, and covariance of the free parameters |
| [similarity_method.py](similarity_method.py) | `SimilarityMethod`: choice of estimator |
| [similarity_aligner.py](similarity_aligner.py) | `SimilarityAligner`: fits a transform, robustly if asked, and measures the error of every pair |
| [world_transformable.py](world_transformable.py) | `WorldTransformable`: cameras and poses that follow a transform of the world |
| [consensus/](consensus/README.md) | Robust alignment by sample consensus |
| [result.py](result.py) | `AlignmentResult`: the transform, inliers, errors, redundancy, and parameter covariance |
