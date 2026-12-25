from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from geo_coordinate import GeoCoordinates, GeodeticCrs, GeodeticPosition
from image_exif_extractor import ExifIFD, ExifMetadata
from PIL.ExifTags import GPS

from ..frames import GeodeticMeasurements
from ..reference import VerticalReference
from .gps_measure_mode import GpsMeasureMode
from .gps_uncertainty import GpsUncertainty
from .positions import PositionPriors


@dataclass(frozen=True)
class ExifPositionReader:
    """
    Reads camera position priors from the GPS tags of images.

    Latitude, longitude, and altitude come from ImageExifExtractor's
    ``gps_coordinate``; the accuracy from ``GPSHPositioningError``, ``GPSDOP``, and
    ``GPSMeasureMode`` (see `GpsUncertainty`). Images without a latitude and
    longitude, or by default with the null position (0, 0), get no prior. An image without an altitude, or with a 2D fix, gets a
    placeholder height, the median of the others, with an infinite vertical
    standard deviation, so it constrains the horizontal position only.

    Parameters
    ----------
    altitude : VerticalReference
        Meaning of ``GPSAltitude``. The Exif standard defines it above sea level,
        so `VerticalReference.orthometric` with the geoid of the area is correct for
        conforming writers (phones, most drones); some writers store ellipsoidal
        heights, which `VerticalReference.ellipsoidal` declares. There is no default,
        because a wrong guess shifts every height by the geoid height, tens of meters.
    uncertainty : GpsUncertainty, default GpsUncertainty()
        How the accuracy of each fix is derived.
    geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
        Datum of the recorded coordinates, WGS 84 for GNSS.
    is_null_island_dropped : bool, default True
        Whether a latitude and longitude of exactly zero, which receivers and apps
        write when they have no fix, is treated as no position.

    Raises
    ------
    ValueError
        If the geoid of ``altitude`` is on an ellipsoid other than that of
        ``geodetic_crs``.
    """

    altitude: VerticalReference
    uncertainty: GpsUncertainty = field(default_factory=GpsUncertainty)
    geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84
    is_null_island_dropped: bool = True

    def __post_init__(self) -> None:
        """Check that the altitudes reach the ellipsoid of the coordinates."""
        self.altitude.check_ellipsoid(self.geodetic_crs, self.geodetic_crs)

    def read(self, metadata: Sequence[ExifMetadata]) -> PositionPriors:
        """
        Read the priors of images.

        Parameters
        ----------
        metadata : Sequence[ExifMetadata]
            Metadata of every image, in image order.

        Returns
        -------
        PositionPriors
            Positions of the images that record one, indexed into ``metadata``.

        Raises
        ------
        ValueError
            If a GPS tag is malformed or a place lies outside the geoid.
        """
        indices: list[int] = []
        latitudes: list[Float64Array] = []
        longitudes: list[Float64Array] = []
        altitudes: list[float] = []
        horizontal: list[float] = []
        vertical: list[float] = []
        for index, image in enumerate(metadata):
            coordinate = image.gps_coordinate
            if coordinate is None or (
                self.is_null_island_dropped
                and not np.any(coordinate.latitude.degree)
                and not np.any(coordinate.longitude.degree)
            ):
                continue
            mode_text = image.find_text(ExifIFD.GPS, GPS.GPSMeasureMode)
            is_height_measured = coordinate.altitude is not None and (
                mode_text is None
                or GpsMeasureMode(mode_text.strip()).is_height_measured
            )
            sigma = self.uncertainty.horizontal_sigma(
                image.find_number(ExifIFD.GPS, GPS.GPSHPositioningError),
                image.find_number(ExifIFD.GPS, GPS.GPSDOP),
            )
            indices.append(index)
            latitudes.append(coordinate.latitude.degree.astype(np.float64))
            longitudes.append(coordinate.longitude.degree.astype(np.float64))
            altitudes.append(
                float(
                    np.asarray(coordinate.altitude.meter, dtype=np.float64).reshape(())
                )
                if coordinate.altitude is not None and is_height_measured
                else np.nan
            )
            horizontal.append(sigma)
            vertical.append(self.uncertainty.vertical_sigma(sigma, is_height_measured))
        latitude = np.concatenate(latitudes) if latitudes else np.zeros(0)
        longitude = np.concatenate(longitudes) if longitudes else np.zeros(0)
        heights = self._ellipsoidal_heights(latitude, longitude, np.array(altitudes))
        return PositionPriors(
            image_indices=np.array(indices, dtype=np.intp),
            measurements=GeodeticMeasurements(
                position=GeodeticPosition(
                    coordinates=GeoCoordinates.from_degrees(
                        latitude=latitude, longitude=longitude
                    ),
                    ellipsoidal_height=heights,
                ),
                horizontal_sigma=np.array(horizontal, dtype=np.float64),
                vertical_sigma=np.array(vertical, dtype=np.float64),
                geodetic_crs=self.geodetic_crs,
            ),
        )

    def _ellipsoidal_heights(
        self, latitude: Float64Array, longitude: Float64Array, altitudes: Float64Array
    ) -> Float64Array:
        """Convert measured altitudes and fill unmeasured ones with the median."""
        is_measured = np.isfinite(altitudes)
        heights = np.zeros(len(altitudes))
        heights[is_measured] = self.altitude.to_ellipsoidal(
            GeoCoordinates.from_degrees(
                latitude=latitude[is_measured], longitude=longitude[is_measured]
            ),
            altitudes[is_measured],
            self.geodetic_crs,
        )
        if np.any(is_measured):
            heights[~is_measured] = np.median(heights[is_measured])
        return heights
