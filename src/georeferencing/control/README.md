# control

## Overview

Ground control and check points: their surveyed positions, their observations in images, their triangulation in a reconstruction, and the georeference fitted to them.

## Components

| Component | Description |
|---|---|
| [points.py](points.py) | `ControlPoints`: names, world coordinates, survey accuracy, and the control or check role |
| [observations.py](observations.py) | `ControlPointObservations`: marked pixels of points in images |
| [triangulator.py](triangulator.py) | `ControlPointTriangulator`: points intersected from calibrated images, with reprojection errors |
| [triangulated_control_points.py](triangulated_control_points.py) | `TriangulatedControlPoints`: triangulated points and their quality |
| [georeferencer.py](georeferencer.py) | `ControlPointGeoreferencer`: fits the georeference to control points and reports their errors |
| [result.py](result.py) | `ControlPointGeoreference`: the georeference, the fit, and the report |
