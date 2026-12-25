# tests

## Overview

Pytest suite for the `georeferencing` package. Conversions are checked against PROJ to below a millimeter.

## Components

| Component | Description |
|---|---|
| [geodetic_samples.py](geodetic_samples.py) | `GeodeticSamples`: random geodetic positions around a place |
| [gtx_grid.py](gtx_grid.py) | `GtxGrid`: a small geoid grid in a format PROJ reads, with known heights |
| [similarity_scene.py](similarity_scene.py) | `SimilarityScene`: points under a known similarity with anisotropic noise |
| [control_scene.py](control_scene.py) | `ControlScene`: nadir images of surveyed ground points with the reconstruction in a model frame |
| [exif_images.py](exif_images.py) | `ExifImage`: GPS tags of synthetic images |
| [test_frames.py](test_frames.py) | Tangent frames against PROJ's topocentric conversion, axes, origins, bases, and accuracy rotated per point |
| [test_reference.py](test_reference.py) | Height references, constant and grid geoids, projected and geographic coordinates against PROJ, and ellipsoidal heights kept on their ellipsoid |
| [test_similarity.py](test_similarity.py) | Similarity transforms, batches, and cameras moved with the world |
| [test_alignment.py](test_alignment.py) | Exactness, optimality, constraints, degenerate pairs, anisotropic information, regional extents, and the reported precision of the estimators |
| [test_consensus.py](test_consensus.py) | Robust alignment against gross errors with every evaluator, residual, sampling, and constraint, screening, and determinism |
| [test_priors.py](test_priors.py) | Error conventions, accuracy sources, Exif GPS reading with missing altitudes and null positions, and a reconstruction georeferenced by GPS priors with missing heights |
| [test_control.py](test_control.py) | Georeferencing by control points: exact recovery, check point accuracy under noise, a mismarked point, triangulation and its angle gate, errors in each point's axes, unsurveyed heights, and statistics |
