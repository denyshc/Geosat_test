"""Image-to-map localisation for a downward-facing CanSat / drone camera.

Give it a nadir photo, the height above ground, the camera's optics and the
compass heading, and it reports where on a satellite basemap the photo was
taken.

    from cansat_geoloc import CameraModel, GeoMap, locate_frame

    cam = CameraModel(focal_length_mm=3.04, sensor_width_mm=3.68,
                      image_width_px=3280, image_height_px=2464)
    basemap = GeoMap.load("satellite.png", 48.1486, 17.1077, gsd_m_per_px=0.30)
    fix = locate_frame(photo, altitude_m=220, heading_deg=35,
                       camera=cam, geomap=basemap)
    print(fix.lat, fix.lon, fix.score)
"""

from .camera import RASPBERRY_PI_CAMERA_V2, CameraModel
from .exif import FrameMetadata, describe, read_metadata
from .geomap import GeoMap, metres_per_degree
from .imageops import BACKEND, HAS_CV2
from .locate import (
    LocationFix,
    PreparedFrame,
    default_scale_search,
    heading_offsets,
    locate_frame,
    prepare_frame,
    warp_tilt,
)
from .matching import (
    TemplateMatcher,
    find_peak,
    match_template,
    peak_sharpness,
    sharpness_radius,
)
from .search import gsd_candidates, search_pose

__version__ = "0.1.0"

__all__ = [
    "BACKEND",
    "HAS_CV2",
    "CameraModel",
    "RASPBERRY_PI_CAMERA_V2",
    "GeoMap",
    "FrameMetadata",
    "read_metadata",
    "describe",
    "metres_per_degree",
    "LocationFix",
    "PreparedFrame",
    "locate_frame",
    "prepare_frame",
    "warp_tilt",
    "default_scale_search",
    "heading_offsets",
    "match_template",
    "TemplateMatcher",
    "search_pose",
    "gsd_candidates",
    "find_peak",
    "sharpness_radius",
    "peak_sharpness",
]
