# similarity_solvers

## Overview

Estimators of the similarity transform between point pairs.

## Components

| Component | Description |
|---|---|
| [closed_form.py](closed_form.py) | `ClosedFormSimilaritySolver`: weighted Umeyama or Horn alignment, batched, under rotation and scale constraints |
| [mahalanobis.py](mahalanobis.py) | `MahalanobisSimilaritySolver`: maximum likelihood under full target covariances by Gauss-Newton |
