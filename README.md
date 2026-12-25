# Georeferencing

## Overview

Georeferencing places 3D reconstructions in the world. It converts world coordinates on the geographic and projected CRSs of [GeoCoordinate](https://github.com/ry-yoshida-dev/GeoCoordinate) into the exact `LocalTangentPlane` of GeoCoordinate, with heights declared as ellipsoidal or orthometric. It aligns reconstructions to measured positions by the similarity alignment of [MultiViewGeometry](https://github.com/ry-yoshida-dev/MultiViewGeometry), weighted by the accuracy of every measurement and rejecting wrong ones by sample consensus. Camera position priors come from Exif GPS tags and georeference a reconstruction by its cameras, alone or with ground control points, which are triangulated, fitted, and reported with the east, north, and up errors of control points, check points, and cameras.

| Choice | Options (default first) |
|---|---|
| `SimilarityMethod` (MultiViewGeometry) | `MAHALANOBIS` (maximum likelihood under each measurement's covariance), `CLOSED_FORM` (Umeyama or Horn) |
| `RotationConstraint` / `ScaleConstraint` (MultiViewGeometry) | `FREE`, `VERTICAL_AXIS`, `FIXED` / `FREE`, `FIXED` |
| `ConsensusEvaluator` (SampleConsensus) | `MAGSAC_PLUS_PLUS`, `MSAC`, `RANSAC`, `LMEDS` |
| `HeightReference` | `ELLIPSOIDAL`, `ORTHOMETRIC` (with a geoid) |
| `CameraAngleConvention` / `MapNorth` | `OMEGA_PHI_KAPPA`, `YAW_PITCH_ROLL` / `GRID`, `TRUE` |
| `PositioningErrorConvention` | `RADIUS_68`, `ONE_SIGMA`, `DISTANCE_ROOT_MEAN_SQUARE`, `CIRCULAR_ERROR_PROBABLE`, `RADIUS_95` |
| `RtkAcceptance` | `FIXED`, `ANY_STATUS` |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/Georeferencing.git
```

## Usage

World coordinates in a projected CRS with heights above the geoid, in a local east-north-up frame:

```python
import numpy as np
from geo_coordinate import GeodeticCrs, JapanPlaneRectangularZone, LocalTangentPlane

from georeferencing import (
    ConstantGeoidUndulation,
    SpatialReference,
    VerticalReference,
)

# With a geoid grid: GridGeoidUndulation(Geoid(GeoidModel.EGM2008, path))
reference = SpatialReference(
    JapanPlaneRectangularZone(9),
    VerticalReference.orthometric(ConstantGeoidUndulation(36.7, GeodeticCrs.JGD2011)),
)
surveyed = np.array(
    [
        [-6000.0, -35000.0, 12.0],
        [-5900.0, -35050.0, 15.0],
        [-5950.0, -34900.0, 9.0],
        [-5980.0, -34960.0, 30.0],
    ]
)
position = reference.to_geodetic(surveyed)
frame = LocalTangentPlane.around(position, geodetic_crs=GeodeticCrs.WGS84)
local = frame.to_local(position)  # east, north, up in meters
```

Align a reconstruction to measured positions whose heights are less accurate, rejecting wrong ones:

```python
from multi_view_geometry import (
    PointCorrespondences,
    RobustAlignmentParameters,
    SimilarityAligner,
)

model_points = np.random.default_rng(0).normal(size=(10, 3))
measured = 2.0 * model_points + [100.0, 200.0, 30.0]
measured[3] += 50.0  # a wrong measurement
deviations = np.tile([0.02, 0.02, 0.05], (10, 1))  # east, north, up in meters
result = SimilarityAligner(robust=RobustAlignmentParameters()).align(
    PointCorrespondences.with_standard_deviations(model_points, measured, deviations)
)
result.similarity.scale  # 2.0; result.is_inlier[3] is False
```

Georeference by ground control points and report the accuracy at check points:

```python
from georeferencing import ControlPointGeoreferencer, ControlPoints

control = ControlPoints(
    names=("GCP1", "GCP2", "GCP3", "CP1"),
    coordinates=surveyed,
    spatial_reference=reference,
    horizontal_sigma=np.full(4, 0.02),
    vertical_sigma=np.full(4, 0.03),
    is_check_point=np.array([False, False, False, True]),
)
model = (local - local[0]) / 4.0  # the same points in a reconstruction
result = ControlPointGeoreferencer().georeference(
    control, model, np.ones(4, dtype=np.bool_), control.tangent_frame()
)
result.report.check.statistics  # RMSE, NSSDA accuracy at 95 %, CE90, and LE90
result.georeference.to_world(model, reference)  # back to `surveyed`
```

With image observations instead of model points, `georeference_observations` triangulates the points first. `ExifPositionReader` turns Exif GPS tags into `PositionPriors`; paired with the cameras of a reconstruction and the `AntennaLeverArm` of the rig as `CameraPriors`, they georeference it with `PositionPriorGeoreferencer`, which reports the error of every camera, or join the control points in `ControlPointGeoreferencer`, whose report then lists the cameras beside the control and check points. `Georeference.camera_poses` exports the cameras to any `SpatialReference`: their centres in world coordinates and their attitudes as omega, phi, and kappa or yaw, pitch, and roll, from grid north with the meridian convergence applied, or from true north.
