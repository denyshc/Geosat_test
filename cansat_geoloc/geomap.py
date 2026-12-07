"""The georeferenced satellite basemap: pixels in, latitude/longitude out."""

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .imageops import imread_gray, to_gray


def metres_per_degree(lat_deg: float) -> Tuple[float, float]:
    """(metres per degree of latitude, metres per degree of longitude).

    Series expansion of the WGS-84 ellipsoid, accurate to a few centimetres
    per degree - far better than the flat 111320 m constant and still cheap.
    """
    phi = math.radians(lat_deg)
    m_lat = 111132.92 - 559.82 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi) \
        - 0.0023 * math.cos(6 * phi)
    m_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi) \
        + 0.118 * math.cos(5 * phi)
    return m_lat, m_lon


@dataclass
class GeoMap:
    """A north-up satellite image plus enough metadata to geolocate a pixel.

    image          : 2-D float32 grayscale, north-up, square pixels.
    gsd_m_per_px   : ground sample distance of the basemap.
    origin_lat/lon : geographic position of the CENTRE of pixel (0, 0).

    The projection is a local equirectangular approximation about the map
    centre. Over the few kilometres a CanSat descent covers that is accurate
    to well under a metre; it is not suitable for a map hundreds of km wide.
    """

    image: np.ndarray
    gsd_m_per_px: float
    origin_lat: float
    origin_lon: float

    def __post_init__(self) -> None:
        self.image = to_gray(np.asarray(self.image))
        if self.gsd_m_per_px <= 0:
            raise ValueError("gsd_m_per_px must be positive")

    # ------------------------------------------------------------ geometry

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]

    @property
    def center_lat(self) -> float:
        return self.pixel_to_latlon(self.width / 2.0, self.height / 2.0)[0]

    def pixel_to_latlon(self, x: float, y: float) -> Tuple[float, float]:
        """Pixel coordinates (x right, y down) to (lat, lon) in degrees."""
        m_lat, m_lon = metres_per_degree(self.origin_lat)
        north_m = -y * self.gsd_m_per_px   # y grows downwards = southwards
        east_m = x * self.gsd_m_per_px
        return self.origin_lat + north_m / m_lat, self.origin_lon + east_m / m_lon

    def latlon_to_pixel(self, lat: float, lon: float) -> Tuple[float, float]:
        m_lat, m_lon = metres_per_degree(self.origin_lat)
        y = -(lat - self.origin_lat) * m_lat / self.gsd_m_per_px
        x = (lon - self.origin_lon) * m_lon / self.gsd_m_per_px
        return x, y

    def contains_latlon(self, lat: float, lon: float) -> bool:
        x, y = self.latlon_to_pixel(lat, lon)
        return 0 <= x < self.width and 0 <= y < self.height

    def distance_m(self, a: Tuple[float, float], b: Tuple[float, float]) -> float:
        """Ground distance in metres between two (lat, lon) pairs."""
        m_lat, m_lon = metres_per_degree((a[0] + b[0]) / 2.0)
        return math.hypot((a[0] - b[0]) * m_lat, (a[1] - b[1]) * m_lon)

    # --------------------------------------------------------- constructors

    @classmethod
    def from_bounds(
        cls,
        image: np.ndarray,
        north: float,
        south: float,
        west: float,
        east: float,
    ) -> "GeoMap":
        """Build from a bounding box, e.g. the extent of a downloaded tile."""
        img = to_gray(np.asarray(image))
        h, w = img.shape
        mid_lat = (north + south) / 2.0
        m_lat, m_lon = metres_per_degree(mid_lat)

        gsd_x = (east - west) * m_lon / w
        gsd_y = (north - south) * m_lat / h
        if gsd_x <= 0 or gsd_y <= 0:
            raise ValueError("bounds are degenerate or the corners are swapped")
        if abs(gsd_x - gsd_y) / max(gsd_x, gsd_y) > 0.02:
            raise ValueError(
                "non-square pixels (%.3f vs %.3f m/px): reproject the basemap "
                "to an equal-scale projection first" % (gsd_x, gsd_y)
            )

        gsd = 0.5 * (gsd_x + gsd_y)
        # origin_lat/lon describe the centre of pixel (0,0), half a pixel in.
        origin_lat = north - 0.5 * gsd / m_lat
        origin_lon = west + 0.5 * gsd / m_lon
        return cls(img, gsd, origin_lat, origin_lon)

    @classmethod
    def from_center(
        cls,
        image: np.ndarray,
        center_lat: float,
        center_lon: float,
        gsd_m_per_px: float,
    ) -> "GeoMap":
        img = to_gray(np.asarray(image))
        h, w = img.shape
        m_lat, m_lon = metres_per_degree(center_lat)
        origin_lat = center_lat + (h / 2.0) * gsd_m_per_px / m_lat
        origin_lon = center_lon - (w / 2.0) * gsd_m_per_px / m_lon
        return cls(img, gsd_m_per_px, origin_lat, origin_lon)

    @classmethod
    def from_web_mercator(
        cls,
        image: np.ndarray,
        center_lat: float,
        center_lon: float,
        zoom: float,
        tile_size: int = 256,
        screen_scale: float = 1.0,
    ) -> "GeoMap":
        """Build from a Google/Bing/OSM-style slippy-map image at a zoom level.

        This is the practical way to get a basemap without any GIS work: take a
        screenshot of a satellite map, note the zoom and the centre coordinate,
        and the resolution follows from the Web Mercator definition

            m/px = 156543.034 * cos(latitude) / 2**zoom

        `screen_scale` accounts for a HiDPI/Retina capture, where the image has
        twice the pixels for the same ground area - pass 2.0 there, or the
        whole thing will be scaled wrong by a factor of two.

        Web Mercator resolution varies with latitude, so this is only valid
        over a small area, which is exactly the case here.
        """
        gsd = (
            156543.03392804097
            * math.cos(math.radians(center_lat))
            / (2.0 ** zoom)
            * (256.0 / tile_size)
            / screen_scale
        )
        return cls.from_center(image, center_lat, center_lon, gsd)

    @classmethod
    def load(
        cls, path: str, center_lat: float, center_lon: float, gsd_m_per_px: float
    ) -> "GeoMap":
        return cls.from_center(imread_gray(path), center_lat, center_lon, gsd_m_per_px)
