from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from image_exif_extractor import ExifEntry, ExifIFD, ExifMetadata, ExifValue
from PIL.ExifTags import GPS


@dataclass(frozen=True)
class ExifImage:
    """GPS tags of a synthetic image."""

    latitude: float | None
    longitude: float | None
    altitude: float | None = None
    positioning_error: float | None = None
    dilution: float | None = None
    measure_mode: str | None = None

    @staticmethod
    def _sexagesimal(degrees: float) -> tuple[ExifValue, ...]:
        magnitude = abs(degrees)
        whole = int(magnitude)
        minutes = (magnitude - whole) * 60.0
        return (float(whole), float(int(minutes)), (minutes - int(minutes)) * 60.0)

    def metadata(self, name: str = "image.jpg") -> ExifMetadata:
        entries: list[ExifEntry] = []
        if self.latitude is not None and self.longitude is not None:
            entries += [
                ExifEntry(
                    ExifIFD.GPS,
                    GPS.GPSLatitudeRef,
                    "N" if self.latitude >= 0.0 else "S",
                ),
                ExifEntry(
                    ExifIFD.GPS, GPS.GPSLatitude, self._sexagesimal(self.latitude)
                ),
                ExifEntry(
                    ExifIFD.GPS,
                    GPS.GPSLongitudeRef,
                    "E" if self.longitude >= 0.0 else "W",
                ),
                ExifEntry(
                    ExifIFD.GPS, GPS.GPSLongitude, self._sexagesimal(self.longitude)
                ),
            ]
        if self.altitude is not None:
            entries += [
                ExifEntry(
                    ExifIFD.GPS, GPS.GPSAltitudeRef, 0 if self.altitude >= 0.0 else 1
                ),
                ExifEntry(ExifIFD.GPS, GPS.GPSAltitude, abs(self.altitude)),
            ]
        if self.positioning_error is not None:
            entries.append(
                ExifEntry(ExifIFD.GPS, GPS.GPSHPositioningError, self.positioning_error)
            )
        if self.dilution is not None:
            entries.append(ExifEntry(ExifIFD.GPS, GPS.GPSDOP, self.dilution))
        if self.measure_mode is not None:
            entries.append(
                ExifEntry(ExifIFD.GPS, GPS.GPSMeasureMode, self.measure_mode)
            )
        return ExifMetadata(path=Path(name), entries=tuple(entries))
