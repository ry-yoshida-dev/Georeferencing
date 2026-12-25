# reference

## Overview

How world coordinates are referenced: the horizontal coordinate reference system and the meaning of heights, made explicit so that orthometric and ellipsoidal heights are never confused.

## Components

| Component | Description |
|---|---|
| [spatial_reference.py](spatial_reference.py) | `SpatialReference`: geographic or projected CRS with a vertical reference, to and from geodetic positions |
| [vertical_reference.py](vertical_reference.py) | `VerticalReference`: ellipsoidal heights, or orthometric heights with their geoid |
| [height_reference.py](height_reference.py) | `HeightReference`: ellipsoid or geoid as the surface heights start from |
| [geoid_undulation.py](geoid_undulation.py) | `GeoidUndulation`: interface of geoid heights above the ellipsoid |
| [geoid_undulations/](geoid_undulations/README.md) | Constant and grid geoid heights |
