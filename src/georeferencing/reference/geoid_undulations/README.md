# geoid_undulations

## Overview

Sources of the geoid height above the ellipsoid.

## Components

| Component | Description |
|---|---|
| [constant.py](constant.py) | `ConstantGeoidUndulation`: one geoid height on a stated datum for a whole site |
| [grid.py](grid.py) | `GridGeoidUndulation`: heights interpolated from the grid of a geoid model, on its datum |
