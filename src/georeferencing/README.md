# georeferencing

## Overview

Georeferencing of 3D reconstructions: the metric frames in which they are placed in the world.

## Components

| Component | Description |
|---|---|
| [accuracy/](accuracy/README.md) | East, north, and up errors of points and their statistics |
| [cameras/](cameras/README.md) | Camera positions and attitudes in a map CRS, in angles from grid or true north |
| [control/](control/README.md) | Ground control and check points, their triangulation, and the georeference fitted to them |
| [frames/](frames/README.md) | Measured positions with their accuracy, moved into local tangent planes |
| [priors/](priors/README.md) | Camera position priors from Exif GPS with per-image accuracy |
| [reference/](reference/README.md) | Coordinate reference systems of world coordinates and the meaning of their heights |
| [georeference.py](georeference.py) | `Georeference`: a local tangent plane and the similarity from model coordinates into it, with exports of points and cameras to a CRS |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
