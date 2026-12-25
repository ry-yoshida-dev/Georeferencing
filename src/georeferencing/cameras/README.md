# cameras

## Overview

Cameras of a georeferenced reconstruction in a map CRS: their positions and their attitudes in angles referred to grid or true north.

## Components

| Component | Description |
|---|---|
| [poses.py](poses.py) | `MapCameraPoses`: camera centres in world coordinates and their rotations to local east, north, and up |
| [angle_convention.py](angle_convention.py) | `CameraAngleConvention`: omega, phi, and kappa, or yaw, pitch, and roll |
| [map_north.py](map_north.py) | `MapNorth`: grid or true north |
