# Georeferencing

## Overview

Georeferencing places 3D reconstructions in the world. World coordinates on any geographic or projected CRS of [GeoCoordinate](https://github.com/ry-yoshida-dev/GeoCoordinate), such as the Japan Plane Rectangular zones or UTM, are converted to local east-north-up or north-east-down frames tangent to the ellipsoid, exactly and in batches. Heights are explicit: ellipsoidal, or orthometric with the geoid that relates them to the ellipsoid.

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
