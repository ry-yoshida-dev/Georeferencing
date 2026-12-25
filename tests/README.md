# tests

## Overview

Pytest suite for the `georeferencing` package. Conversions are checked against PROJ to below a millimeter.

## Components

| Component | Description |
|---|---|
| [geodetic_samples.py](geodetic_samples.py) | `GeodeticSamples`: random geodetic positions around a place |
| [gtx_grid.py](gtx_grid.py) | `GtxGrid`: a small geoid grid in a format PROJ reads, with known heights |
| [test_frames.py](test_frames.py) | Tangent frames against PROJ's topocentric conversion, axes, origins, bases, and accuracy rotated per point |
| [test_reference.py](test_reference.py) | Height references, constant and grid geoids, and projected and geographic coordinates against PROJ |
