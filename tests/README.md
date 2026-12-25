# tests

## Overview

Pytest suite for the `georeferencing` package. Conversions are checked against PROJ to below a millimeter.

## Components

| Component | Description |
|---|---|
| [geodetic_samples.py](geodetic_samples.py) | `GeodeticSamples`: random geodetic positions around a place |
| [test_frames.py](test_frames.py) | Tangent frames against PROJ's topocentric conversion, axes, origins, bases, and accuracy rotated per point |
