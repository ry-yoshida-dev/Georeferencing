# control

## Overview

Ground control and check points: their surveyed positions, their observations in images, their triangulation in a reconstruction, the georeference fitted to them, and its accuracy.

## Components

| Component | Description |
|---|---|
| [control_points.py](control_points.py) | `ControlPoints`: names, world coordinates, survey accuracy, and the control or check role |
| [control_point_observations.py](control_point_observations.py) | `ControlPointObservations`: marked pixels of points in images |
| [control_point_triangulator.py](control_point_triangulator.py) | `ControlPointTriangulator`: points intersected from calibrated images, with reprojection errors |
| [triangulated_control_points.py](triangulated_control_points.py) | `TriangulatedControlPoints`: triangulated points and their quality |
| [control_point_georeferencer.py](control_point_georeferencer.py) | `ControlPointGeoreferencer`: fits the georeference to control points and reports errors |
| [control_point_georeference.py](control_point_georeference.py) | `ControlPointGeoreference`: the georeference, the fit, and the report |
| [accuracy_report.py](accuracy_report.py) | `AccuracyReport`: errors at control and check points |
| [point_residuals.py](point_residuals.py) | `PointResiduals`: east, north, and up errors of named points |
| [residual_statistics.py](residual_statistics.py) | `ResidualStatistics`: root mean square, mean, and maximum errors |
