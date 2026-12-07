"""A synthetic world, so the algorithm can be proved before any photo exists.

No drone imagery has been captured yet, so the test rig builds its own ground
truth: a procedurally generated aerial scene at fine resolution, from which we
derive (a) a coarse 'satellite basemap' and (b) simulated camera frames taken
at a known latitude, longitude, altitude and heading, degraded the way a real
sensor degrades them.

Because the true position is known exactly, localisation error comes out in
metres rather than as a vague impression that the match 'looks right'.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .camera import CameraModel
from .geomap import GeoMap
from .imageops import crop_center, gaussian_blur, resize, rotate_expand, to_gray


# ------------------------------------------------------------------- terrain

def _value_noise(shape: Tuple[int, int], cell: int, rng: np.random.Generator) -> np.ndarray:
    """One octave of smooth noise: random lattice upsampled bicubically."""
    h, w = shape
    gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
    lattice = rng.random((gh, gw)).astype(np.float32)
    im = Image.fromarray(lattice).resize((w, h), resample=Image.BICUBIC)
    return np.asarray(im, dtype=np.float32)


def fractal_noise(
    shape: Tuple[int, int], rng: np.random.Generator, octaves: int = 5, cell: int = 256
) -> np.ndarray:
    """Sum of octaves - gives terrain-like structure at every scale.

    Structure at every scale matters: a scene that is only coarsely varying
    would match equally well at many offsets, and a scene that is only fine
    noise would stop matching the moment it is resampled.
    """
    out = np.zeros(shape, dtype=np.float32)
    amplitude, total = 1.0, 0.0
    for i in range(octaves):
        out += amplitude * _value_noise(shape, max(2, cell >> i), rng)
        total += amplitude
        amplitude *= 0.55
    out /= total
    return (out - out.min()) / max(1e-6, float(np.ptp(out)))


def generate_world(
    width: int = 2400,
    height: int = 2400,
    seed: int = 7,
    gsd: float = 0.15,
) -> np.ndarray:
    """A plausible aerial scene: fields, roads, a river, buildings.

    Returns float32 grayscale in [0, 1]. `gsd` only informs how large the
    drawn features should be in pixels, so a road comes out road-width.
    """
    rng = np.random.default_rng(seed)
    base = fractal_noise((height, width), rng, octaves=6, cell=512)
    img = 0.32 + 0.36 * base

    canvas = Image.fromarray((img * 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)

    def px(metres: float) -> int:
        return max(1, int(round(metres / gsd)))

    # Feature counts are per square kilometre, so changing the world size or
    # the truth GSD keeps the landscape looking the same density.
    area_km2 = (width * gsd) * (height * gsd) / 1e6

    def count(per_km2: float) -> int:
        return max(1, int(round(per_km2 * area_km2)))

    # --- agricultural fields -------------------------------------------
    # Most of the ground. Gentle tone differences rather than hard contrast,
    # which is what makes a real landscape genuinely difficult to match.
    for _ in range(count(360)):
        cx, cy = rng.integers(0, width), rng.integers(0, height)
        fw = rng.integers(px(70), px(300))
        fh = rng.integers(px(70), px(300))
        ang = rng.random() * math.pi
        pts = []
        for dx, dy in ((-fw, -fh), (fw, -fh), (fw, fh), (-fw, fh)):
            jx = dx / 2.0 + rng.normal(0, fw * 0.03)
            jy = dy / 2.0 + rng.normal(0, fh * 0.03)
            pts.append((
                cx + jx * math.cos(ang) - jy * math.sin(ang),
                cy + jx * math.sin(ang) + jy * math.cos(ang),
            ))
        tone = int(rng.integers(70, 190))
        draw.polygon(pts, fill=tone, outline=max(0, tone - 25))

        # Plough lines: fine directional texture inside some fields.
        if rng.random() < 0.45:
            spacing = px(rng.uniform(5, 11))
            n = int(max(fw, fh) / spacing)
            for i in range(-n, n + 1):
                off = i * spacing
                ax = cx + off * math.cos(ang + math.pi / 2) - (fh / 2) * math.sin(ang)
                ay = cy + off * math.sin(ang + math.pi / 2) + (fh / 2) * math.cos(ang)
                bx = ax + fh * math.sin(ang)
                by = ay - fh * math.cos(ang)
                draw.line([(ax, ay), (bx, by)], fill=max(0, tone - 12), width=1)

    # --- woodland -------------------------------------------------------
    # Dark, blobby, low-texture patches. These are the parts of a scene that
    # correlate poorly and drag a fix towards low confidence.
    for _ in range(count(28)):
        cx, cy = rng.integers(0, width), rng.integers(0, height)
        r = rng.integers(px(40), px(130))
        pts = []
        for k in range(14):
            a = 2 * math.pi * k / 14
            rr = r * rng.uniform(0.6, 1.3)
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        draw.polygon(pts, fill=int(rng.integers(45, 72)))

    # --- river ----------------------------------------------------------
    x, y = -px(50), float(rng.integers(0, height))
    ang = rng.normal(0, 0.3)
    river = [(x, y)]
    while x < width + px(50):
        ang = max(-1.0, min(1.0, ang + rng.normal(0, 0.22)))
        x += px(90) * math.cos(ang)
        y += px(90) * math.sin(ang)
        river.append((x, y))
    draw.line(river, fill=34, width=px(18), joint="curve")

    # --- roads ----------------------------------------------------------
    for _ in range(count(55)):
        x, y = rng.integers(0, width), rng.integers(0, height)
        ang = rng.random() * 2 * math.pi
        pts = [(x, y)]
        for _ in range(rng.integers(4, 9)):
            ang += rng.normal(0, 0.3)
            step = rng.integers(px(120), px(420))
            x += step * math.cos(ang)
            y += step * math.sin(ang)
            pts.append((x, y))
        draw.line(pts, fill=int(rng.integers(190, 225)), width=px(6), joint="curve")
        draw.line(pts, fill=int(rng.integers(120, 160)), width=max(1, px(1)))

    # --- settlements -----------------------------------------------------
    # Buildings cluster into villages instead of blanketing the map, so some
    # frames land on dense detail and others on near-empty farmland.
    for _ in range(count(9)):
        hx, hy = rng.integers(0, width), rng.integers(0, height)
        spread = px(rng.uniform(40, 110))
        for _ in range(int(rng.integers(12, 45))):
            bx = int(hx + rng.normal(0, spread))
            by = int(hy + rng.normal(0, spread))
            bw, bh = rng.integers(px(5), px(16)), rng.integers(px(5), px(16))
            shadow = px(2)
            draw.rectangle([bx + shadow, by + shadow, bx + bw + shadow, by + bh + shadow],
                           fill=52)
            draw.rectangle([bx, by, bx + bw, by + bh], fill=int(rng.integers(150, 235)))

    out = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.clip(gaussian_blur(out, 0.7), 0.0, 1.0)


# --------------------------------------------------------------- the test rig

@dataclass
class SyntheticWorld:
    """Ground truth at fine resolution, plus the coarse basemap derived from it."""

    truth: np.ndarray          # fine-resolution scene
    truth_gsd: float           # m/px of `truth`
    center_lat: float
    center_lon: float

    def basemap(self, gsd: float, blur_sigma: float = 0.8) -> GeoMap:
        """Downsample the truth into a 'satellite' basemap at a coarser GSD.

        The basemap is deliberately coarser and softer than the truth, so the
        simulated drone frame and the basemap never share pixels - which is
        the whole difficulty of the real problem.
        """
        if gsd < self.truth_gsd:
            raise ValueError("basemap GSD must be coarser than the truth GSD")
        factor = self.truth_gsd / gsd
        img = resize(gaussian_blur(self.truth, blur_sigma),
                     self.truth.shape[1] * factor, self.truth.shape[0] * factor)
        return GeoMap.from_center(img, self.center_lat, self.center_lon, gsd)

    def geo(self) -> GeoMap:
        """The truth as a GeoMap, for converting sample points to lat/lon."""
        return GeoMap.from_center(
            self.truth, self.center_lat, self.center_lon, self.truth_gsd
        )

    def safe_margin_px(self, camera: CameraModel, altitude_m: float) -> int:
        """Distance from the world edge at which a frame still fits entirely.

        Half the footprint diagonal, because the frame may be taken at any
        heading and the cut-out has to cover the rotated rectangle.
        """
        fw, fh = camera.footprint_m(altitude_m)
        return int(math.ceil(math.hypot(fw, fh) / self.truth_gsd / 2.0)) + 8

    def random_latlon(
        self, camera: CameraModel, altitude_m: float, rng: np.random.Generator
    ) -> Tuple[float, float]:
        """A capture point guaranteed to lie wholly inside the world."""
        margin = self.safe_margin_px(camera, altitude_m)
        h, w = self.truth.shape
        if w - 2 * margin <= 1 or h - 2 * margin <= 1:
            raise ValueError(
                "world is too small for a %.0f m footprint at %.0f m altitude: "
                "need more than %d px a side, have %dx%d. Build a bigger world, "
                "lower the altitude, or use a coarser truth GSD."
                % (camera.footprint_m(altitude_m)[0], altitude_m, 2 * margin, w, h)
            )
        geo = self.geo()
        x = rng.integers(margin, w - margin)
        y = rng.integers(margin, h - margin)
        return geo.pixel_to_latlon(float(x), float(y))

    def capture(
        self,
        lat: float,
        lon: float,
        altitude_m: float,
        heading_deg: float,
        camera: CameraModel,
        noise: float = 0.03,
        blur_sigma: float = 0.6,
        brightness: float = 1.0,
        contrast: float = 1.0,
        gamma: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Render the frame a nadir camera would record at that pose.

        This is the exact inverse of steps 1 and 2, so a correct pipeline must
        recover (lat, lon) to within the basemap's own resolution.

        `gamma` applies a non-linear tone curve. Brightness and contrast are
        affine and normalised correlation is blind to them by construction, so
        gamma is the knob that actually tests robustness - it stands in for the
        genuinely hard part of the real problem, where the drone frame and the
        satellite mosaic were taken by different sensors, in different seasons,
        under a different sun.
        """
        rng = rng or np.random.default_rng()
        geo = self.geo()
        cx, cy = geo.latlon_to_pixel(lat, lon)

        # Footprint in truth pixels.
        fw_m, fh_m = camera.footprint_m(altitude_m)
        fw = fw_m / self.truth_gsd
        fh = fh_m / self.truth_gsd

        # Cut a square big enough that rotating it still covers the footprint.
        half = int(math.ceil(math.hypot(fw, fh) / 2.0)) + 4
        x0, y0 = int(round(cx)) - half, int(round(cy)) - half
        x1, y1 = int(round(cx)) + half, int(round(cy)) + half
        if x0 < 0 or y0 < 0 or x1 > self.truth.shape[1] or y1 > self.truth.shape[0]:
            raise ValueError(
                "capture at (%.6f, %.6f) falls outside the world; move it "
                "inwards or lower the altitude" % (lat, lon)
            )
        patch = self.truth[y0:y1, x0:x1]

        # The camera's top edge points along `heading`, so rotate the
        # north-up patch counter-clockwise by +heading. The pipeline undoes it.
        rotated, _ = rotate_expand(patch, heading_deg)
        framed = crop_center(rotated, int(round(fw)), int(round(fh)))

        # Resample to the sensor's actual pixel count.
        frame = resize(framed, camera.image_width_px, camera.image_height_px)

        # Sensor and atmosphere: defocus, tone curve, photon noise, exposure.
        frame = gaussian_blur(frame, blur_sigma)
        if gamma != 1.0:
            frame = np.clip(frame, 0.0, 1.0) ** gamma
        frame = (frame - 0.5) * contrast + 0.5
        frame = frame * brightness
        if noise > 0:
            frame = frame + rng.normal(0.0, noise, frame.shape).astype(np.float32)
        return np.clip(frame, 0.0, 1.0).astype(np.float32)


def build_world(
    seed: int = 7,
    size: int = 3200,
    truth_gsd: float = 0.15,
    center_lat: float = 48.1486,
    center_lon: float = 17.1077,
) -> SyntheticWorld:
    """Default world: 3200 px at 0.15 m/px, i.e. 480 m square.

    Centred on Bratislava so the printed coordinates look plausible. The size
    is chosen so a ~150 m footprint can wander a few hundred metres and still
    sit entirely inside the world.
    """
    return SyntheticWorld(
        truth=generate_world(size, size, seed=seed, gsd=truth_gsd),
        truth_gsd=truth_gsd,
        center_lat=center_lat,
        center_lon=center_lon,
    )
