"""The pipeline: a drone frame plus telemetry in, a latitude/longitude out.

    1. rescale   the frame so one pixel covers the same ground as one basemap pixel
    2. rotate    the frame so its top edge points north
    3. (tilt)    deferred - see `warp_tilt` for the hook and the maths
    4. match     slide it over the basemap, take the correlation peak as the fix
"""

import math
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .camera import CameraModel
from .geomap import GeoMap
from .imageops import (
    crop_center,
    largest_inscribed_rect,
    preprocess,
    rescale,
    rotate_expand,
    to_gray,
)
from .matching import TemplateMatcher, find_peak, peak_sharpness, sharpness_radius

MIN_TEMPLATE_PX = 24


@dataclass
class PreparedFrame:
    """A drone frame after steps 1-3, ready to be slid across the basemap."""

    image: np.ndarray              # north-up, at basemap scale, preprocessed
    mask: Optional[np.ndarray]     # None once the blank corners are cropped away
    source_gsd: float              # m/px of the original frame
    scale_factor: float            # applied resize factor (source_gsd / map_gsd)
    heading_deg: float
    ground_size_m: Tuple[float, float]


@dataclass
class LocationFix:
    """Where the pipeline thinks the frame was taken."""

    lat: float
    lon: float
    map_x: float                   # basemap pixel coords of the frame centre
    map_y: float
    score: float                   # peak normalised correlation, -1 to 1
    sharpness: float               # peak / best rival peak; > ~1.2 is healthy
    heading_deg: float
    scale_factor: float
    gsd_used: float                # m/px assumed for the frame
    template_size: Tuple[int, int]
    candidates: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def confident(self) -> bool:
        """Cheap gate for 'should the flight computer believe this fix'."""
        return self.score >= 0.25 and self.sharpness >= 1.20

    def __str__(self) -> str:
        return (
            "%.6f, %.6f  (score %.3f, sharpness %.2f, %s)"
            % (self.lat, self.lon, self.score, self.sharpness,
               "confident" if self.confident else "LOW CONFIDENCE")
        )


# ------------------------------------------------------------------ step 1-3

def prepare_frame(
    image: np.ndarray,
    altitude_m: float,
    heading_deg: float,
    camera: CameraModel,
    map_gsd: float,
    scale_multiplier: float = 1.0,
    preprocess_mode: str = "gradient",
    keep_mask: bool = False,
) -> PreparedFrame:
    """Steps 1-3: put the frame on the basemap's scale and orientation.

    heading_deg is the compass bearing (0 = north, 90 = east) that the TOP of
    the image points towards - for a nadir camera on a fixed mount that is the
    airframe yaw. We undo it with a clockwise rotation of the same size.

    scale_multiplier lets the caller probe altitudes either side of the
    reported one; 1.0 trusts the altimeter exactly.
    """
    gray = to_gray(np.asarray(image))

    # --- step 1: ground resolution -------------------------------------
    source_gsd = camera.gsd(altitude_m)
    scale = (source_gsd / map_gsd) * scale_multiplier
    scaled = rescale(gray, scale)

    if min(scaled.shape) < MIN_TEMPLATE_PX:
        raise ValueError(
            "frame shrinks to %dx%d px at basemap scale - too small to match. "
            "The altitude (%.0f m) or the basemap GSD (%.2f m/px) is probably "
            "wrong, or you need a finer basemap."
            % (scaled.shape[1], scaled.shape[0], altitude_m, map_gsd)
        )

    # --- step 2: north-up ------------------------------------------------
    # Positive angle is counter-clockwise, so undoing a bearing means -heading.
    rotated, mask = rotate_expand(scaled, -heading_deg)

    if keep_mask:
        prepared, out_mask = rotated, mask
    else:
        # Drop the blank corners the rotation created rather than masking them.
        rw, rh = largest_inscribed_rect(scaled.shape[1], scaled.shape[0], heading_deg)
        prepared, out_mask = crop_center(rotated, rw, rh), None
        if min(prepared.shape) < MIN_TEMPLATE_PX:
            raise ValueError("nothing useful left after cropping the rotation corners")

    # --- step 3: gimbal tilt --------------------------------------------
    # Deliberately skipped for this prototype - see warp_tilt().

    prepared = preprocess(prepared, preprocess_mode)
    if out_mask is not None:
        prepared = prepared * out_mask

    return PreparedFrame(
        image=prepared,
        mask=out_mask,
        source_gsd=source_gsd,
        scale_factor=scale,
        heading_deg=heading_deg,
        # The prepared frame is at basemap scale, so its ground size is just
        # its pixel size times the basemap GSD.
        ground_size_m=(prepared.shape[1] * map_gsd, prepared.shape[0] * map_gsd),
    )


# -------------------------------------------------------------------- step 4

def locate_frame(
    image: np.ndarray,
    altitude_m: float,
    heading_deg: float,
    camera: CameraModel,
    geomap: GeoMap,
    scale_search: Optional[Sequence[float]] = None,
    heading_search: Optional[Sequence[float]] = None,
    preprocess_mode: str = "gradient",
    use_mask: bool = False,
) -> LocationFix:
    """Full pipeline. Returns the best fix found.

    scale_search   : multipliers on the altitude-derived scale to try, e.g.
                     (0.9, 0.95, 1.0, 1.05, 1.1) to absorb altimeter error.
                     None means trust the altitude exactly.
    heading_search : offsets in degrees to add to the reported heading, for
                     when the magnetometer is only roughly trusted.
                     None means trust the heading exactly.
    use_mask       : keep the rotation corners and mask them out instead of
                     cropping. Retains more of the frame at the cost of a
                     slower, slightly noisier correlation.
    """
    scales = list(scale_search) if scale_search else [1.0]
    offsets = list(heading_search) if heading_search else [0.0]

    map_image = preprocess(geomap.image, preprocess_mode)
    matcher = TemplateMatcher(map_image)

    best: Optional[LocationFix] = None
    candidates: List[Tuple[float, float]] = []

    for scale_mult in scales:
        for offset in offsets:
            heading = heading_deg + offset
            frame = prepare_frame(
                image,
                altitude_m,
                heading,
                camera,
                geomap.gsd_m_per_px,
                scale_multiplier=scale_mult,
                preprocess_mode=preprocess_mode,
                keep_mask=use_mask,
            )

            th, tw = frame.image.shape
            if th > map_image.shape[0] or tw > map_image.shape[1]:
                raise ValueError(
                    "frame footprint (%dx%d basemap px) exceeds the basemap "
                    "(%dx%d). Use a larger basemap or a lower altitude."
                    % (tw, th, map_image.shape[1], map_image.shape[0])
                )

            score_map = matcher.match(frame.image, frame.mask)
            x, y, peak = find_peak(score_map)
            candidates.append((scale_mult, peak))

            if best is None or peak > best.score:
                cx = x + (tw - 1) / 2.0
                cy = y + (th - 1) / 2.0
                lat, lon = geomap.pixel_to_latlon(cx, cy)
                best = LocationFix(
                    lat=lat,
                    lon=lon,
                    map_x=cx,
                    map_y=cy,
                    score=peak,
                    sharpness=peak_sharpness(
                        score_map, sharpness_radius(frame.image.shape)),
                    heading_deg=heading,
                    scale_factor=frame.scale_factor,
                    gsd_used=frame.source_gsd,
                    template_size=(tw, th),
                )

    assert best is not None
    best.candidates = candidates
    if not best.confident:
        warnings.warn(
            "low-confidence fix (score %.3f, sharpness %.2f): the frame may be "
            "over featureless or repetitive ground, or outside the basemap"
            % (best.score, best.sharpness),
            stacklevel=2,
        )
    return best


# ---------------------------------------------------------- step 3, deferred

def warp_tilt(
    image: np.ndarray,
    pitch_deg: float,
    roll_deg: float,
    camera: CameraModel,
) -> np.ndarray:
    """Rectify an off-nadir frame to a virtual nadir view. NOT IMPLEMENTED.

    Left as a stub on purpose - the brief defers tilt until real DJI gimbal
    telemetry is available. For whoever picks it up:

    A tilted pinhole view of flat ground differs from the nadir view by a pure
    homography, so no depth information is needed:

        H = K @ R @ inv(K)

    with K the intrinsic matrix built from `camera` (fx = fy = focal_mm /
    pixel_pitch_mm, principal point at the image centre) and R the rotation
    taking the gimbal frame to the nadir frame, i.e. R = Rx(-pitch) @ Ry(-roll)
    in the camera's own axes. Apply with cv2.warpPerspective, then carry the
    valid-pixel mask through, because rectifying a tilt leaves a trapezoid
    rather than a rectangle and those blanks must stay out of the correlator.

    Two things change once this is live: the GSD is no longer constant across
    the frame (the far edge is further away, so it must be rectified before
    step 1 rather than after), and DJI reports gimbal pitch as -90 deg for
    straight down, so convert before use.
    """
    raise NotImplementedError(
        "gimbal tilt correction is deferred to phase 2 - see the docstring "
        "for the homography to implement"
    )


def default_scale_search(relative_error: float = 0.10, steps: int = 5) -> List[float]:
    """Scale multipliers spanning +/- `relative_error` around the reported altitude.

    A barometric altimeter that has not been zeroed on the launch site, or a
    GPS altitude over uneven terrain, is easily 10% out - and a 10% scale error
    is enough to break the correlation outright.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if steps == 1:
        return [1.0]
    return list(np.linspace(1.0 - relative_error, 1.0 + relative_error, steps))


def heading_offsets(span_deg: float = 20.0, step_deg: float = 5.0) -> List[float]:
    """Heading offsets spanning +/- span_deg, for an uncertain magnetometer."""
    n = int(math.floor(span_deg / step_deg))
    return [i * step_deg for i in range(-n, n + 1)]
