"""Recover camera and pose metadata from a drone photo.

The camera is not chosen yet, so the prototype should not depend on anyone
typing in a sensor width. Most drone JPEGs already carry what we need:

  * standard EXIF gives the focal length, the image size and often a GPS fix
  * DJI (and Autel, Parrot, Skydio) additionally write an XMP block with the
    height above the launch point and the gimbal angles

Anything missing just comes back as None, and the caller falls back to
searching for it. Nothing here is required for the pipeline to run.
"""

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from PIL import Image

from .camera import CameraModel

# Standard EXIF tag numbers, so we do not depend on Pillow's name table.
_FOCAL_LENGTH = 0x920A
_FOCAL_35MM = 0xA405
_EXIF_IFD = 0x8769
_GPS_IFD = 0x8825
_MAKE = 0x010F
_MODEL = 0x0110

# XMP keys written by the common drone makers.
_XMP_KEYS = {
    "relative_altitude_m": ("RelativeAltitude",),
    "absolute_altitude_m": ("AbsoluteAltitude",),
    "gimbal_yaw_deg": ("GimbalYawDegree", "GimbalYaw"),
    "gimbal_pitch_deg": ("GimbalPitchDegree", "GimbalPitch"),
    "gimbal_roll_deg": ("GimbalRollDegree", "GimbalRoll"),
    "flight_yaw_deg": ("FlightYawDegree", "FlightYaw"),
}


@dataclass
class FrameMetadata:
    """Whatever could be read from one photo. Every field may be None."""

    image_width_px: Optional[int] = None
    image_height_px: Optional[int] = None
    focal_length_mm: Optional[float] = None
    focal_35mm: Optional[float] = None
    make: Optional[str] = None
    model: Optional[str] = None

    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    gps_altitude_m: Optional[float] = None

    relative_altitude_m: Optional[float] = None
    absolute_altitude_m: Optional[float] = None
    gimbal_yaw_deg: Optional[float] = None
    gimbal_pitch_deg: Optional[float] = None
    gimbal_roll_deg: Optional[float] = None
    flight_yaw_deg: Optional[float] = None

    # ------------------------------------------------------------ derived

    @property
    def heading_deg(self) -> Optional[float]:
        """Best available bearing for the top of the image.

        Gimbal yaw is preferred over airframe yaw: on a gimballed camera the
        two differ whenever the gimbal is panned away from straight ahead.
        """
        for value in (self.gimbal_yaw_deg, self.flight_yaw_deg):
            if value is not None:
                return value % 360.0
        return None

    @property
    def altitude_m(self) -> Optional[float]:
        """Height above the ground, if anything in the file implies it.

        RelativeAltitude is height above the take-off point, which is what the
        pipeline wants as long as the drone took off near the imaged ground.
        GPS altitude is above sea level and is NOT interchangeable with it.
        """
        return self.relative_altitude_m

    @property
    def is_near_nadir(self) -> bool:
        """DJI writes -90 for straight down. Tilt is not corrected yet, so a
        frame far off nadir will match poorly however good the search is."""
        if self.gimbal_pitch_deg is None:
            return True  # unknown; assume the user pointed it down
        return abs(abs(self.gimbal_pitch_deg) - 90.0) <= 5.0

    def camera(self, sensor_width_mm: Optional[float] = None) -> Optional[CameraModel]:
        """Build a CameraModel from what was found, if that is possible.

        Preference order:
          1. true focal length + a sensor width the caller supplies
          2. the 35mm-equivalent focal length, which implies the field of view
             on its own and so needs no sensor dimensions at all
        """
        if self.image_width_px is None or self.image_height_px is None:
            return None

        if self.focal_length_mm and sensor_width_mm:
            return CameraModel(
                focal_length_mm=self.focal_length_mm,
                sensor_width_mm=sensor_width_mm,
                image_width_px=self.image_width_px,
                image_height_px=self.image_height_px,
            )

        if self.focal_35mm:
            return CameraModel.from_35mm_equivalent(
                self.focal_35mm, self.image_width_px, self.image_height_px
            )
        return None

    def summary(self) -> str:
        bits = []
        if self.make or self.model:
            bits.append(("%s %s" % (self.make or "", self.model or "")).strip())
        if self.image_width_px:
            bits.append("%dx%d px" % (self.image_width_px, self.image_height_px))
        if self.focal_length_mm:
            bits.append("f=%.2f mm" % self.focal_length_mm)
        if self.focal_35mm:
            bits.append("%.0f mm equiv" % self.focal_35mm)
        if self.relative_altitude_m is not None:
            bits.append("alt %.1f m AGL" % self.relative_altitude_m)
        if self.heading_deg is not None:
            bits.append("heading %.1f deg" % self.heading_deg)
        if self.gimbal_pitch_deg is not None:
            bits.append("pitch %.1f deg" % self.gimbal_pitch_deg)
        if self.gps_lat is not None:
            bits.append("GPS %.6f, %.6f" % (self.gps_lat, self.gps_lon))
        return ", ".join(bits) if bits else "no usable metadata"


def _to_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def _dms_to_degrees(dms: Any, ref: Optional[str]) -> Optional[float]:
    """EXIF stores coordinates as degrees/minutes/seconds plus a hemisphere."""
    try:
        d, m, s = (float(v) for v in dms)
    except (TypeError, ValueError):
        return None
    deg = d + m / 60.0 + s / 3600.0
    if ref and str(ref).upper() in ("S", "W"):
        deg = -deg
    return deg


def _read_xmp(path: str) -> Dict[str, float]:
    """Pull the drone maker's XMP block out of the file and parse the numbers.

    Done with a regex over the raw bytes rather than an XML parser: the block
    is a small, well-known, flat set of attributes, and makers vary enough in
    namespace prefix that matching on the local name is more robust.
    """
    try:
        with open(path, "rb") as handle:
            blob = handle.read(512 * 1024)   # the XMP sits early in the file
    except OSError:
        return {}

    start = blob.find(b"<x:xmpmeta")
    if start < 0:
        return {}
    end = blob.find(b"</x:xmpmeta>", start)
    text = blob[start:end if end > 0 else len(blob)].decode("utf-8", "ignore")

    out = {}
    for field, names in _XMP_KEYS.items():
        for name in names:
            # Matches both attribute form and element form, any namespace.
            match = re.search(
                r'[:<]%s(?:[^>]*?)[=>]\s*"?\s*([+-]?\d+(?:\.\d+)?)' % name, text
            )
            if match:
                value = _to_float(match.group(1))
                if value is not None:
                    out[field] = value
                    break
    return out


def read_metadata(path: str) -> FrameMetadata:
    """Read EXIF and XMP from a photo. Never raises on missing or odd data."""
    meta = FrameMetadata()

    try:
        with Image.open(path) as im:
            meta.image_width_px, meta.image_height_px = im.size
            exif = im.getexif()
    except Exception:  # noqa: BLE001 - a bad file must not kill the pipeline
        return meta

    if exif:
        meta.make = str(exif.get(_MAKE)).strip() if exif.get(_MAKE) else None
        meta.model = str(exif.get(_MODEL)).strip() if exif.get(_MODEL) else None

        try:
            sub = exif.get_ifd(_EXIF_IFD)
        except Exception:  # noqa: BLE001
            sub = {}
        meta.focal_length_mm = _to_float(sub.get(_FOCAL_LENGTH))
        meta.focal_35mm = _to_float(sub.get(_FOCAL_35MM))

        try:
            gps = exif.get_ifd(_GPS_IFD)
        except Exception:  # noqa: BLE001
            gps = {}
        if gps:
            meta.gps_lat = _dms_to_degrees(gps.get(2), gps.get(1))
            meta.gps_lon = _dms_to_degrees(gps.get(4), gps.get(3))
            alt = _to_float(gps.get(6))
            if alt is not None:
                # GPSAltitudeRef 1 means below sea level.
                meta.gps_altitude_m = -alt if gps.get(5) == 1 else alt

    for key, value in _read_xmp(path).items():
        setattr(meta, key, value)

    return meta


def describe(path: str) -> str:
    """One-line human summary. Handy for checking a photo before a run."""
    return "%s: %s" % (path, read_metadata(path).summary())
