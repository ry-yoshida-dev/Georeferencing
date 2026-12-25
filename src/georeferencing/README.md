# georeferencing

## Overview

Georeferencing of 3D reconstructions: the metric frames in which they are placed in the world.

## Components

| Component | Description |
|---|---|
| [alignment/](alignment/README.md) | Similarity transforms between point sets under constraints |
| [control/](control/README.md) | Ground control and check points, their triangulation, the georeference fitted to them, and its accuracy |
| [frames/](frames/README.md) | Local frames tangent to the ellipsoid and positions with accuracy in them |
| [priors/](priors/README.md) | Camera position priors from Exif GPS with per-image accuracy |
| [reference/](reference/README.md) | Coordinate reference systems of world coordinates and the meaning of their heights |
| [georeference.py](georeference.py) | `Georeference`: a tangent frame and the similarity from model coordinates into it |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
