# frames

## Overview

Measured positions with their accuracy, and their move into the `LocalTangentPlane` of GeoCoordinate, the metric frame in which reconstructions are aligned to the world.

## Components

| Component | Description |
|---|---|
| [geodetic_measurements.py](geodetic_measurements.py) | `GeodeticMeasurements`: measured geodetic positions with horizontal and vertical accuracy, moved into a plane |
| [local_positions.py](local_positions.py) | `LocalPositions`: positions in a plane with information matrices |
