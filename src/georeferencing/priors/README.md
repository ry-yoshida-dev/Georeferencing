# priors

## Overview

Camera position priors from the GPS tags of images, with the accuracy of every fix, and the georeference of a reconstruction fitted to them.

## Components

| Component | Description |
|---|---|
| [exif_position_reader.py](exif_position_reader.py) | `ExifPositionReader`: positions, heights, and accuracies from Exif GPS tags and DJI RTK records, checked against the recorded map datum |
| [positions.py](positions.py) | `PositionPriors`: measured geodetic positions of some images, indexed into the image list |
| [gps_uncertainty_estimator.py](gps_uncertainty_estimator.py) | `GpsUncertaintyEstimator`: standard deviations from RTK records, the reported error, the dilution of precision, or a default |
| [rtk_acceptance.py](rtk_acceptance.py) | `RtkAcceptance`: which RTK solutions keep the accuracy they report |
| [positioning_error_convention.py](positioning_error_convention.py) | `PositioningErrorConvention`: statistical meaning of a reported horizontal error |
| [gps_measure_mode.py](gps_measure_mode.py) | `GpsMeasureMode`: 2D or 3D fix |
| [camera_priors.py](camera_priors.py) | `CameraPriors`: cameras of a reconstruction paired with the measured positions of their antennas |
| [lever_arm.py](lever_arm.py) | `AntennaLeverArm`: offset of the GNSS antenna from the camera centre |
| [georeferencer.py](georeferencer.py) | `PositionPriorGeoreferencer`: fits the georeference to the priors and reports the error of each camera |
| [result.py](result.py) | `PositionPriorGeoreference`: the georeference, the fit, and the camera errors |
