"""Camera geometry: turning altitude + optics into a ground sample distance.

Step 1 of the pipeline. Everything downstream needs to know how many metres of
ground a single image pixel covers, because that is the only quantity that lets
us put the drone frame and the satellite basemap on a common scale.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class CameraModel:
    """A pinhole camera described the way a datasheet describes it.

    focal_length_mm : true focal length of the lens (NOT the 35mm equivalent).
    sensor_width_mm : physical width of the active sensor area.
    image_width_px  : width of the images the camera actually produces.
    image_height_px : height of the images the camera actually produces.
    sensor_height_mm: physical height. If omitted it is derived from the image
                      aspect ratio, which assumes square pixels (nearly always
                      true for modern sensors).
    """

    focal_length_mm: float
    sensor_width_mm: float
    image_width_px: int
    image_height_px: int
    sensor_height_mm: Optional[float] = None

    def __post_init__(self) -> None:
        if self.focal_length_mm <= 0:
            raise ValueError("focal_length_mm must be positive")
        if self.sensor_width_mm <= 0:
            raise ValueError("sensor_width_mm must be positive")
        if self.image_width_px <= 0 or self.image_height_px <= 0:
            raise ValueError("image dimensions must be positive")

    # ---------------------------------------------------------------- optics

    @property
    def sensor_height(self) -> float:
        """Sensor height in mm, derived from aspect ratio when not supplied."""
        if self.sensor_height_mm is not None:
            return self.sensor_height_mm
        return self.sensor_width_mm * self.image_height_px / self.image_width_px

    @property
    def pixel_pitch_mm(self) -> float:
        """Physical size of one pixel on the sensor, in mm."""
        return self.sensor_width_mm / self.image_width_px

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.sensor_width_mm / (2 * self.focal_length_mm)))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.sensor_height / (2 * self.focal_length_mm)))

    # ------------------------------------------------------------- geometry

    def gsd(self, altitude_m: float) -> float:
        """Ground sample distance in metres per pixel, for a nadir camera.

            GSD = altitude * pixel_pitch / focal_length

        Both pitch and focal length are in mm so the units cancel and the
        result inherits the units of `altitude_m`.

        This is the small-angle / flat-ground approximation: it is exact at the
        image centre and stretches slightly towards the corners. At the
        altitudes a CanSat sees (a few hundred metres, narrow FOV) the corner
        error is well under a percent, so we ignore it.
        """
        if altitude_m <= 0:
            raise ValueError("altitude_m must be positive (height above the ground, not AMSL)")
        return altitude_m * self.pixel_pitch_mm / self.focal_length_mm

    def footprint_m(self, altitude_m: float) -> Tuple[float, float]:
        """(width, height) of the ground patch covered by one frame, in metres."""
        g = self.gsd(altitude_m)
        return g * self.image_width_px, g * self.image_height_px

    def altitude_for_gsd(self, gsd_m_per_px: float) -> float:
        """Inverse of `gsd` - useful for planning a flight."""
        return gsd_m_per_px * self.focal_length_mm / self.pixel_pitch_mm

    # --------------------------------------------------------- constructors

    @classmethod
    def from_fov(
        cls,
        hfov_deg: float,
        image_width_px: int,
        image_height_px: int,
        focal_length_mm: float = 4.0,
    ) -> "CameraModel":
        """Build a model when you only know the horizontal field of view.

        GSD depends only on the ratio pitch/focal, so the absolute focal length
        is arbitrary here - we pick one and solve for the sensor width that
        produces the requested FOV.
        """
        sensor_width = 2 * focal_length_mm * math.tan(math.radians(hfov_deg) / 2)
        return cls(focal_length_mm, sensor_width, image_width_px, image_height_px)

    @classmethod
    def from_focal_px(
        cls, focal_length_px: float, image_width_px: int, image_height_px: int
    ) -> "CameraModel":
        """Build a model from a calibration matrix's fx (in pixels).

        This is the most reliable source if you have run a chessboard
        calibration: fx already folds the pitch and the focal length together.
        """
        if focal_length_px <= 0:
            raise ValueError("focal_length_px must be positive")
        # Choose pitch = 1 mm/px notionally; only the ratio matters.
        return cls(
            focal_length_mm=focal_length_px,
            sensor_width_mm=float(image_width_px),
            image_width_px=image_width_px,
            image_height_px=image_height_px,
        )

    @classmethod
    def from_35mm_equivalent(
        cls, equiv_focal_mm: float, image_width_px: int, image_height_px: int
    ) -> "CameraModel":
        """Build from the '24mm equivalent' figure quoted in drone marketing.

        A 35mm-equivalent focal length is defined against a 36 mm wide frame,
        so the implied FOV is all we need.
        """
        hfov = math.degrees(2 * math.atan(36.0 / (2 * equiv_focal_mm)))
        return cls.from_fov(hfov, image_width_px, image_height_px)


# A camera most CanSat teams actually fly. Always check against your own
# datasheet before trusting a number here.
RASPBERRY_PI_CAMERA_V2 = CameraModel(
    focal_length_mm=3.04,
    sensor_width_mm=3.68,
    sensor_height_mm=2.76,
    image_width_px=3280,
    image_height_px=2464,
)
