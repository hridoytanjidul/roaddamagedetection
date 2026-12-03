"""
Read the GPS position and capture time stored inside a photo (EXIF metadata).

Phones and many cameras write the position of the *camera* into each photo when
location tagging is switched on. This module only reads that value back; it never
guesses a location from the picture itself. If the photo has no GPS tags (location
tagging off, screenshot, image edited or sent through a messaging app that strips
metadata), the result is None and the detection is stored without a location.

    from src.gps.exif import read_exif_location
    loc = read_exif_location("photo.jpg")    # ExifLocation(lat=23.81, lon=90.41, ...) or None
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image

GPS_IFD = 0x8825          # pointer to the GPS block
EXIF_IFD = 0x8769         # pointer to the Exif block (DateTimeOriginal lives here)
DATETIME_ORIGINAL = 0x9003
DATETIME = 0x0132
# GPS tag numbers (EXIF 2.3 spec)
LAT_REF, LAT, LON_REF, LON, ALT_REF, ALT = 1, 2, 3, 4, 5, 6
H_POS_ERROR = 31          # GPSHPositioningError, metres (not written by every device)


@dataclass
class ExifLocation:
    lat: float
    lon: float
    altitude_m: float | None = None
    accuracy_m: float | None = None


def _num(x) -> float:
    """EXIF rationals come as IFDRational, (num, den) tuples or plain numbers."""
    if isinstance(x, tuple) and len(x) == 2:
        return float(x[0]) / float(x[1]) if x[1] else 0.0
    return float(x)


def dms_to_decimal(dms, ref: str) -> float:
    """(degrees, minutes, seconds) + 'N'/'S'/'E'/'W' → signed decimal degrees."""
    d, m, s = (_num(v) for v in dms)
    value = d + m / 60.0 + s / 3600.0
    return -value if str(ref).strip().upper() in ("S", "W") else value


def read_exif_location(path: str | Path) -> ExifLocation | None:
    """Return the camera position stored in the photo, or None if there is none."""
    try:
        with Image.open(path) as im:
            gps = im.getexif().get_ifd(GPS_IFD)
    except Exception:
        return None
    if not gps or LAT not in gps or LON not in gps:
        return None
    try:
        lat = dms_to_decimal(gps[LAT], gps.get(LAT_REF, "N"))
        lon = dms_to_decimal(gps[LON], gps.get(LON_REF, "E"))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    # (0, 0) is what some apps write when they have no fix; treat it as missing.
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (abs(lat) < 1e-9 and abs(lon) < 1e-9):
        return None
    alt = None
    if ALT in gps:
        try:
            alt = _num(gps[ALT])
            if gps.get(ALT_REF) in (1, b"\x01"):
                alt = -alt
        except (TypeError, ValueError, ZeroDivisionError):
            alt = None
    acc = None
    if H_POS_ERROR in gps:
        try:
            acc = _num(gps[H_POS_ERROR])
        except (TypeError, ValueError, ZeroDivisionError):
            acc = None
    return ExifLocation(round(lat, 7), round(lon, 7), alt, acc)


def read_exif_datetime(path: str | Path) -> datetime | None:
    """When the photo was taken (camera clock, no time zone), or None."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            raw = exif.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL) or exif.get(DATETIME)
    except Exception:
        return None
    if not raw:
        return None
    try:
        return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def valid_lat_lon(lat, lon) -> tuple[float, float] | None:
    """Validate user-typed coordinates. Returns (lat, lon) or None."""
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    if -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0):
        return round(lat, 7), round(lon, 7)
    return None
