# Georeferencing

## Overview

Georeferencing places 3D reconstructions in the world. World coordinates on any geographic or projected CRS of [GeoCoordinate](https://github.com/ry-yoshida-dev/GeoCoordinate), such as the Japan Plane Rectangular zones or UTM, are converted to local east-north-up or north-east-down frames tangent to the ellipsoid, exactly and in batches. Heights are explicit: ellipsoidal, or orthometric with the geoid that relates them to the ellipsoid. Reconstructions are aligned to measured positions by a similarity transform, in closed form (Umeyama or Horn) or by maximum likelihood under the full covariance of every measurement, with free, vertical-axis, or fixed rotation and free or fixed scale. Wrong measurements are rejected first by sample consensus (MAGSAC++ by default) on [SampleConsensus](https://github.com/ry-yoshida-dev/SampleConsensus). Camera position priors are read from Exif GPS tags through [ImageExifExtractor](https://github.com/ry-yoshida-dev/ImageExifExtractor), with an accuracy per image from its reported error or dilution of precision.

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/Georeferencing.git
```

## Usage

```python
import numpy as np
from geo_coordinate import GeoCoordinates, GeodeticPosition

from georeferencing import TangentFrame

position = GeodeticPosition(
    GeoCoordinates.from_degrees(
        latitude=np.array([35.6812, 35.6830]), longitude=np.array([139.7671, 139.7690])
    ),
    ellipsoidal_height=np.array([40.0, 160.0]),
)
frame = TangentFrame.around(position)
local = frame.from_geodetic(position)  # (2, 3) east, north, up in meters
back = frame.to_geodetic(local)
```

World coordinates on a projected CRS with heights above the geoid:

```python
from geo_coordinate import GeodeticCrs, JapanPlaneRectangularZone

from georeferencing import ConstantGeoidUndulation, SpatialReference, VerticalReference

reference = SpatialReference(
    JapanPlaneRectangularZone(9),
    VerticalReference.orthometric(
        ConstantGeoidUndulation(36.7)
    ),  # or GridGeoidUndulation
)
position = reference.to_geodetic(
    np.array([[-6000.0, -35000.0, 12.0]]), GeodeticCrs.WGS84
)
reference.from_geodetic(position, GeodeticCrs.WGS84)  # [[-6000., -35000., 12.]]
```

Align a reconstruction to measured positions whose heights are less accurate:

```python
from georeferencing import (
    PointCorrespondences,
    RobustAlignmentParameters,
    SimilarityAligner,
)

model_points = np.random.default_rng(0).normal(size=(10, 3))
measured = 2.0 * model_points + [100.0, 200.0, 30.0]
deviations = np.tile([0.02, 0.02, 0.05], (10, 1))  # east, north, up in meters
result = SimilarityAligner(robust=RobustAlignmentParameters()).align(
    PointCorrespondences.with_standard_deviations(model_points, measured, deviations)
)
result.similarity.scale  # 2.0
cameras_in_world = result.similarity.transform_camera(
    cameras
)  # CameraParameter cameras
```

Camera positions from Exif GPS as priors in a tangent frame:

```python
from image_exif_extractor import ExifExtractor

from georeferencing import ExifPositionReader, GridGeoidUndulation

geoid = VerticalReference.orthometric(
    GridGeoidUndulation(egm2008)
)  # Exif altitudes are above sea level
priors = ExifPositionReader(geoid).read(
    [ExifExtractor().extract(path) for path in paths]
)
frame = priors.tangent_frame()
local = priors.to_local(
    frame
)  # positions and information matrices of priors.image_indices
alignment = SimilarityAligner(robust=RobustAlignmentParameters()).align(
    PointCorrespondences.from_local_positions(
        model_centers[priors.image_indices], local
    )
)
```
