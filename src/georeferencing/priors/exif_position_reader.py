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
from .gps_uncertainty_estimator import GpsUncertaintyEstimator
from .positions import PositionPriors


@dataclass(frozen=True)
class ExifPositionReader:
    """
    Reads camera position priors from the GPS tags of images.

    Latitude, longitude, and altitude come from ImageExifExtractor's
    ``gps_coordinate``; the accuracy from the RTK standard deviations DJI drones
    record in XMP, ``GPSHPositioningError``, ``GPSDOP``, and ``GPSMeasureMode`` (see
    `GpsUncertaintyEstimator`). Images without a latitude and longitude, or by default with
    the null position (0, 0), get no prior. An image without an altitude, with a 2D
    fix, or with a measure mode Exif does not define gets a placeholder height, the
    median of the others, with an infinite vertical standard deviation, so it
    constrains the horizontal position only.

    Parameters
    ----------
    altitude : VerticalReference
        Meaning of ``GPSAltitude``. The Exif standard defines it above sea level,
        so `VerticalReference.orthometric` with the geoid of the area is correct for
        conforming writers such as phones; other writers store ellipsoidal heights,
        which `VerticalReference.ellipsoidal` declares. DJI drones differ by model and
        firmware: RTK models write the ellipsoidal height of their RTK solution (as
        in their MRK files) unless set to write heights above EGM96, as DJI Pilot 2
        offers, while older consumer models write a barometric or EGM96 altitude.
        There is no default, because a wrong guess shifts every height by the geoid
        height, tens of meters.
    uncertainty_estimator : GpsUncertaintyEstimator, default GpsUncertaintyEstimator()
        How the accuracy of each fix is derived.
    geodetic_crs : GeodeticCrs, default GeodeticCrs.WGS84
        Datum of the recorded coordinates: WGS 84 for GNSS alone, the datum of the
        correction service for RTK, such as JGD2011 for Japanese network RTK.
    is_null_island_dropped : bool, default True
        Whether a latitude and longitude of exactly zero, which receivers and apps
        write when they have no fix, is treated as no position.
    is_map_datum_checked : bool, default True
        Whether an image whose ``GPSMapDatum`` names a datum other than
        ``geodetic_crs`` is refused. Writers that always record ``WGS-84``, whatever
        the correction service of their RTK, need this off.

    Raises
    ------
    ValueError
        If the geoid of ``altitude`` is on an ellipsoid other than that of
        ``geodetic_crs``.
    """

    altitude: VerticalReference
    uncertainty_estimator: GpsUncertaintyEstimator = field(
        default_factory=GpsUncertaintyEstimator
    )
    geodetic_crs: GeodeticCrs = GeodeticCrs.WGS84
    is_null_island_dropped: bool = True
    is_map_datum_checked: bool = True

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
            If a GPS or RTK tag is malformed, a recorded map datum differs from
            ``geodetic_crs``, or a place lies outside the geoid.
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
            self._check_map_datum(image, index)
            is_height_measured = (
                coordinate.altitude is not None and self._is_height_measured(image)
            )
            horizontal_sigma, vertical_sigma = (
                self.uncertainty_estimator.standard_deviations(
                    image.find_number(ExifIFD.GPS, GPS.GPSHPositioningError),
                    image.find_number(ExifIFD.GPS, GPS.GPSDOP),
                    image.rtk_accuracy,
                    is_height_measured,
                )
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
            horizontal.append(horizontal_sigma)
            vertical.append(vertical_sigma)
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

    @staticmethod
    def _is_height_measured(image: ExifMetadata) -> bool:
        """Whether the fix measured its height, as far as its measure mode tells."""
        text = image.find_text(ExifIFD.GPS, GPS.GPSMeasureMode)
        if text is None:
            return True
        mode = GpsMeasureMode.from_text(text)
        return mode is not None and mode.is_height_measured

    def _check_map_datum(self, image: ExifMetadata, index: int) -> None:
        """Refuse an image recorded on another known datum."""
        if not self.is_map_datum_checked or image.gps_map_datum is None:
            return
        recorded = image.gps_map_datum.geodetic_crs
        if recorded is not None and recorded is not self.geodetic_crs:
            raise ValueError(
                f"image {index} records its position on {recorded.label}, "
                + f"not on {self.geodetic_crs.label}"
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
