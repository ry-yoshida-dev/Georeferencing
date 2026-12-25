# reference

## Overview

How world coordinates are referenced: the horizontal coordinate reference system and the meaning of heights, made explicit so that orthometric and ellipsoidal heights are never confused.

## Components

| Component | Description |
|---|---|
| [spatial.py](spatial.py) | `SpatialReference`: geographic or projected CRS with a vertical reference, to and from geodetic positions |
| [vertical.py](vertical.py) | `VerticalReference`: ellipsoidal heights, or orthometric heights with their geoid, and the ellipsoid they reach |
| [height.py](height.py) | `HeightReference`: ellipsoid or geoid as the surface heights start from |
| [geoid_undulation.py](geoid_undulation.py) | `GeoidUndulation`: interface of geoid heights above the ellipsoid of a datum |
| [geoid_undulations/](geoid_undulations/README.md) | Constant and grid geoid heights |
