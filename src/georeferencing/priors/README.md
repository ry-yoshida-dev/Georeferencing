# priors

## Overview

Camera position priors from the GPS tags of images, with the accuracy of every fix, ready to align a reconstruction in a tangent frame.

## Components

| Component | Description |
|---|---|
| [exif_position_reader.py](exif_position_reader.py) | `ExifPositionReader`: positions, heights, and accuracies from Exif GPS tags |
| [position_priors.py](position_priors.py) | `PositionPriors`: geodetic positions of images with horizontal and vertical standard deviations |
| [gps_uncertainty.py](gps_uncertainty.py) | `GpsUncertainty`: standard deviations from the reported error, the dilution of precision, or a default |
| [positioning_error_convention.py](positioning_error_convention.py) | `PositioningErrorConvention`: statistical meaning of a reported horizontal error |
| [gps_measure_mode.py](gps_measure_mode.py) | `GpsMeasureMode`: 2D or 3D fix |
