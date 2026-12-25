# frames

## Overview

Cartesian frames in meters tangent to the ellipsoid, the metric frames in which reconstructions are aligned to the world, and measured positions expressed in them with their accuracy.

## Components

| Component | Description |
|---|---|
| [tangent.py](tangent.py) | `TangentFrame`: exact rigid map between geodetic or Earth-centred coordinates and a local frame at an origin |
| [tangent_axes.py](tangent_axes.py) | `TangentAxes`: east-north-up or north-east-down axes |
| [origin_placement.py](origin_placement.py) | `OriginPlacement`: centroid or median of positions as the origin |
| [east_north_up_basis.py](east_north_up_basis.py) | `EastNorthUpBasis`: east, north, and up directions at many places |
| [geodetic_measurements.py](geodetic_measurements.py) | `GeodeticMeasurements`: measured geodetic positions with horizontal and vertical accuracy, moved into a frame |
| [local_positions.py](local_positions.py) | `LocalPositions`: positions in a frame with information matrices |
