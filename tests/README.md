# tests

## Overview

Pytest suite for the `georeferencing` package. Conversions are checked against PROJ to below a millimeter.

## Components

| Component | Description |
|---|---|
| [geodetic_samples.py](geodetic_samples.py) | `GeodeticSamples`: random geodetic positions around a place |
| [gtx_grid.py](gtx_grid.py) | `GtxGrid`: a small geoid grid in a format PROJ reads, with known heights |
| [random_similarity.py](random_similarity.py) | `RandomSimilarity`: a known similarity between a reconstruction and the world |
| [control_scene.py](control_scene.py) | `ControlScene`: nadir images of surveyed ground points with the reconstruction in a model frame |
| [exif_images.py](exif_images.py) | `ExifImage`: GPS tags of synthetic images |
| [test_frames.py](test_frames.py) | Measurements moved into local tangent planes: accuracy rotated per point, origins among them, and the datum check |
| [test_reference.py](test_reference.py) | Height references, constant and grid geoids on their datum, projected and geographic coordinates against PROJ, and ellipsoidal and orthometric heights kept on their ellipsoid |
| [test_priors.py](test_priors.py) | Error conventions, accuracy sources including RTK records, Exif GPS reading with missing altitudes, null positions, and map datums, a geoid on another ellipsoid, and a reconstruction georeferenced by GPS priors with missing heights |
| [test_control.py](test_control.py) | Georeferencing by control points: exact recovery, check point accuracy under noise, a mismarked point, triangulation, its angle gate, and its errors across the seam of a panorama, errors in each point's axes, unsurveyed heights, points surveyed horizontally or in height only, and statistics |
| [test_camera_priors.py](test_camera_priors.py) | Georeferencing by camera positions: the antenna lever arm, long ones and with wrong fixes, rejected fixes, and a joint fit with control points |
| [test_cameras.py](test_cameras.py) | Camera attitudes in both angle conventions, also at their gimbal lock, grid north against map coordinates of the meridian, and positions in world coordinates |
