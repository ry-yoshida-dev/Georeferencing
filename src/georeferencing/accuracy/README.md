# accuracy

## Overview

Accuracy of a georeference: the east, north, and up errors of points against their measured positions, and their summary.

## Components

| Component | Description |
|---|---|
| [report.py](report.py) | `AccuracyReport`: errors at control and check points and cameras |
| [point_residuals.py](point_residuals.py) | `PointResiduals`: east, north, and up errors of named points |
| [residual_statistics.py](residual_statistics.py) | `ResidualStatistics`: root mean square, mean, and maximum errors, and the NSSDA and ASPRS accuracy figures |
