# Georeferencing

## Overview

Georeferencing places 3D reconstructions in the world. Positions are converted between geodetic coordinates, Earth-centred coordinates, and local east-north-up or north-east-down frames tangent to the ellipsoid, exactly and in batches, on top of [GeoCoordinate](https://github.com/ry-yoshida-dev/GeoCoordinate).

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
