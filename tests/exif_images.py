from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from image_exif_extractor import ExifEntry, ExifIFD, ExifMetadata, ExifValue, XmpPacket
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
    map_datum: str | None = None
    rtk: tuple[float, float, float, int] | None = None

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
        if self.map_datum is not None:
            entries.append(ExifEntry(ExifIFD.GPS, GPS.GPSMapDatum, self.map_datum))
        return ExifMetadata(path=Path(name), entries=tuple(entries), xmp=self._xmp())

    def _xmp(self) -> XmpPacket | None:
        if self.rtk is None:
            return None
        north, east, height, flag = self.rtk
        return XmpPacket(
            text='<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
            + f'drone-dji:RtkStdLat="{north}" drone-dji:RtkStdLon="{east}" '
            + f'drone-dji:RtkStdHgt="{height}" drone-dji:RtkFlag="{flag}"/>'
        )
