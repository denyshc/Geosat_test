"""Localisation when the pose is not known - no magnetometer, unknown camera.

`locate.locate_frame` assumes you can tell it the heading and the altitude. A
CanSat with no magnetometer can tell you neither: it tumbles under its
parachute, so the frame could be at any of 360 degrees, and if the camera is
not yet chosen the ground resolution is unknown too.

Searching that blindly is expensive - every candidate orientation needs its own
rotation, crop and correlation. So the search is coarse-to-fine:

  1. shrink both basemap and frame hard, sweep the whole orientation (and
     scale) space cheaply, and keep a shortlist of promising poses
  2. re-test each shortlisted pose at full resolution, against a small crop of
     the basemap around it, with fine steps

The coarse pass is where rotation tolerance comes from. A big template
decorrelates within a degree or two of rotation error, which would force an
impractically fine sweep; a heavily shrunk template stays correlated over
several degrees, so a coarse sweep can find the neighbourhood and the fine pass
can pin it down.
"""

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .camera import CameraModel
from .geomap import GeoMap
from .imageops import (
    crop_center,
    largest_inscribed_rect,
    preprocess,
    rescale,
    resize,
    rotate_expand,
    to_gray,
)
from .locate import MIN_TEMPLATE_PX, LocationFix
from .matching import TemplateMatcher, find_peak, peak_sharpness, sharpness_radius

# Half-diagonal, in pixels, that the coarse template is shrunk towards. Small
# enough to tolerate a several-degree rotation step, large enough to still
# carry the scene's structure.
COARSE_TEMPLATE_RADIUS_PX = 55.0


def _prepare_rotated(
    scaled_gray: np.ndarray,
    heading_deg: float,
    preprocess_mode: str,
    keep_mask: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Rotate an already-rescaled frame to north-up and make it matchable."""
    rotated, mask = rotate_expand(scaled_gray, -heading_deg)
    if keep_mask:
        template, out_mask = rotated, mask
    else:
        rw, rh = largest_inscribed_rect(
            scaled_gray.shape[1], scaled_gray.shape[0], heading_deg
        )
        template, out_mask = crop_center(rotated, rw, rh), None

    template = preprocess(template, preprocess_mode)
    if out_mask is not None:
        template = template * out_mask
    return template, out_mask


def gsd_candidates(low: float, high: float, steps: int = 9) -> List[float]:
    """Candidate ground resolutions, spaced geometrically.

    Geometric rather than linear because what matters to the correlation is
    the ratio between the guess and the truth, not the absolute difference.
    """
    if low <= 0 or high < low:
        raise ValueError("need 0 < low <= high")
    if steps < 2:
        return [math.sqrt(low * high)]
    return list(np.geomspace(low, high, steps))


def search_pose(
    image: np.ndarray,
    geomap: GeoMap,
    camera: Optional[CameraModel] = None,
    altitude_m: Optional[float] = None,
    frame_gsd: Optional[float] = None,
    gsd_range: Optional[Tuple[float, float]] = None,
    gsd_steps: int = 9,
    heading_deg: Optional[float] = None,
    heading_step_deg: float = 6.0,
    top_k: int = 6,
    refine_gsd_steps: int = 3,
    refine_heading_steps: int = 5,
    polish_top_k: int = 3,
    polish_rounds: int = 3,
    polish_points: int = 7,
    polish_heading_step_deg: float = 0.2,
    polish_gsd_tolerance: float = 0.003,
    preprocess_mode: str = "gradient",
    coarse_use_mask: bool = False,
    refine_use_mask: bool = True,
    coarse_factor: Optional[int] = None,
    verbose: bool = False,
) -> LocationFix:
    """Localise a frame whose heading and/or scale are unknown.

    Scale may be given three ways, in order of preference:
      * `camera` + `altitude_m` - computed exactly, as in the known-pose path
      * `frame_gsd`             - you already know metres per pixel
      * `gsd_range`             - (low, high) bounds to search between

    `heading_deg=None` (the default) sweeps the full 360 degrees. Pass a value
    if you do happen to know roughly which way the camera pointed - it cuts the
    work by a factor of about sixty.
    """
    gray_frame = to_gray(np.asarray(image))
    map_gsd = geomap.gsd_m_per_px

    # ---------------------------------------------------- the search space
    if camera is not None and altitude_m is not None:
        gsds = [camera.gsd(altitude_m)]
    elif frame_gsd is not None:
        gsds = [frame_gsd]
    elif gsd_range is not None:
        gsds = gsd_candidates(gsd_range[0], gsd_range[1], gsd_steps)
    else:
        raise ValueError(
            "scale is unconstrained: pass camera+altitude_m, or frame_gsd, "
            "or gsd_range=(low, high) to search between"
        )

    if heading_deg is None:
        n = max(1, int(round(360.0 / heading_step_deg)))
        headings = [i * 360.0 / n for i in range(n)]
    else:
        headings = [float(heading_deg)]

    # ------------------------------------------------------- coarse sweep
    # Shrink so the typical template has a small radius; that is what buys
    # tolerance to the coarse heading step.
    mid_gsd = gsds[len(gsds) // 2]
    full_diag = math.hypot(*gray_frame.shape[:2]) * (mid_gsd / map_gsd)
    if coarse_factor is None:
        coarse_factor = int(max(2, min(12, round(full_diag / 2.0 / COARSE_TEMPLATE_RADIUS_PX))))

    coarse_map_gray = resize(
        geomap.image, geomap.width / coarse_factor, geomap.height / coarse_factor
    )
    coarse_map = preprocess(coarse_map_gray, preprocess_mode)
    coarse_matcher = TemplateMatcher(coarse_map)

    if verbose:
        print("coarse factor %d -> basemap %dx%d, %d gsd x %d headings = %d probes"
              % (coarse_factor, coarse_map.shape[1], coarse_map.shape[0],
                 len(gsds), len(headings), len(gsds) * len(headings)))

    candidates: List[Tuple[float, float, float, float, float]] = []
    for gsd in gsds:
        scaled = rescale(gray_frame, gsd / map_gsd / coarse_factor)
        if min(scaled.shape) < MIN_TEMPLATE_PX:
            continue
        for hd in headings:
            template, mask = _prepare_rotated(
                scaled, hd, preprocess_mode, keep_mask=coarse_use_mask)
            if (template.shape[0] > coarse_map.shape[0]
                    or template.shape[1] > coarse_map.shape[1]
                    or min(template.shape) < MIN_TEMPLATE_PX):
                continue
            score = coarse_matcher.match(template, mask)
            x, y, peak = find_peak(score, subpixel=False)
            cx = (x + (template.shape[1] - 1) / 2.0) * coarse_factor
            cy = (y + (template.shape[0] - 1) / 2.0) * coarse_factor
            candidates.append((peak, cx, cy, gsd, hd))

    if not candidates:
        raise ValueError(
            "no usable pose in the search space - the frame is probably much "
            "larger or much smaller than the basemap at every candidate scale"
        )

    candidates.sort(key=lambda c: -c[0])
    shortlist = candidates[:max(1, top_k)]
    if verbose:
        print("shortlist: " + ", ".join(
            "%.0f deg @ %.3f m/px (%.3f)" % (c[4], c[3], c[0]) for c in shortlist))

    # --------------------------------------------------------- fine refine
    full_map = preprocess(geomap.image, preprocess_mode)
    margin = coarse_factor * 3 + 16

    # Rescaling the frame is the expensive part and many candidates share a
    # scale, so results are reused across the shortlist.
    scaled_cache = {}

    def scaled_at(gsd: float) -> np.ndarray:
        key = round(gsd / map_gsd, 6)
        if key not in scaled_cache:
            scaled_cache[key] = rescale(gray_frame, gsd / map_gsd)
        return scaled_cache[key]

    def probe(cx: float, cy: float, gsd: float, hd: float) -> Optional[LocationFix]:
        """Match one (scale, heading) against a window of the basemap."""
        scaled = scaled_at(gsd)
        if min(scaled.shape) < MIN_TEMPLATE_PX:
            return None
        template, mask = _prepare_rotated(
            scaled, hd, preprocess_mode, keep_mask=refine_use_mask)
        th, tw = template.shape
        if th > full_map.shape[0] or tw > full_map.shape[1]:
            return None

        # A window of the basemap around the candidate, clamped to the map and
        # always at least template-sized.
        win_w = min(full_map.shape[1], tw + 2 * margin)
        win_h = min(full_map.shape[0], th + 2 * margin)
        x0 = max(0, min(int(round(cx - win_w / 2.0)), full_map.shape[1] - win_w))
        y0 = max(0, min(int(round(cy - win_h / 2.0)), full_map.shape[0] - win_h))
        window = full_map[y0:y0 + win_h, x0:x0 + win_w]

        score = TemplateMatcher(window).match(template, mask)
        x, y, peak = find_peak(score)
        fx = x0 + x + (tw - 1) / 2.0
        fy = y0 + y + (th - 1) / 2.0
        lat, lon = geomap.pixel_to_latlon(fx, fy)
        return LocationFix(
            lat=lat, lon=lon, map_x=fx, map_y=fy,
            score=peak, sharpness=peak_sharpness(score, sharpness_radius(template.shape)),
            heading_deg=hd % 360.0, scale_factor=gsd / map_gsd,
            gsd_used=gsd, template_size=(tw, th),
        )

    gsd_span = 1.0 if len(gsds) == 1 else (gsds[1] / gsds[0])
    searching_heading = heading_deg is None and refine_heading_steps > 1
    heading_grid = (
        2.0 * heading_step_deg / (refine_heading_steps - 1) if searching_heading else 0.0
    )
    refined: List[LocationFix] = []

    for _, cx, cy, gsd, hd in shortlist:
        if refine_gsd_steps > 1 and gsd_span > 1.0:
            fine_gsds = list(np.geomspace(gsd / gsd_span, gsd * gsd_span, refine_gsd_steps))
        else:
            fine_gsds = [gsd]

        if searching_heading:
            fine_headings = list(np.linspace(
                hd - heading_step_deg, hd + heading_step_deg, refine_heading_steps))
        else:
            fine_headings = [hd]

        local_best: Optional[LocationFix] = None
        for g in fine_gsds:
            for h in fine_headings:
                fix = probe(cx, cy, g, h)
                if fix is not None and (local_best is None or fix.score > local_best.score):
                    local_best = fix
        if local_best is not None:
            refined.append(local_best)

    if not refined:
        raise ValueError("refinement found no valid pose")

    # --------------------------------------------------------- polish
    # Coordinate descent on heading and scale. Each round sweeps a bracket,
    # then shrinks it around the winner, so a wide initial uncertainty
    # converges in a few cheap passes instead of needing one impossibly fine
    # grid up front.
    points = max(3, polish_points | 1)          # odd, so 'no change' is tested
    shrink = points // 2
    initial_gsd_bracket = (
        gsd_span ** (1.0 / (refine_gsd_steps - 1))
        if refine_gsd_steps > 1 and gsd_span > 1.0 else 1.0
    )

    def polish(fix: LocationFix) -> LocationFix:
        heading_bracket = heading_grid / 2.0
        gsd_bracket = initial_gsd_bracket
        for _ in range(polish_rounds):
            if heading_bracket >= polish_heading_step_deg:
                for delta in np.linspace(-heading_bracket, heading_bracket, points):
                    if abs(delta) < 1e-12:
                        continue
                    cand = probe(fix.map_x, fix.map_y, fix.gsd_used,
                                 fix.heading_deg + float(delta))
                    if cand is not None and cand.score > fix.score:
                        fix = cand
                heading_bracket /= shrink

            if gsd_bracket >= 1.0 + polish_gsd_tolerance:
                for ratio in np.geomspace(1.0 / gsd_bracket, gsd_bracket, points):
                    if abs(ratio - 1.0) < 1e-12:
                        continue
                    cand = probe(fix.map_x, fix.map_y,
                                 fix.gsd_used * float(ratio), fix.heading_deg)
                    if cand is not None and cand.score > fix.score:
                        fix = cand
                gsd_bracket = gsd_bracket ** (1.0 / shrink)
        return fix

    # A score on the refine grid is a poor proxy for the score after polishing:
    # the true heading can sit a degree off the nearest grid point, and a
    # degree is enough to halve the correlation of a full-size template. Rank
    # by refine score alone and the correct pose is discarded before polish
    # ever sees it - so polish the leading few and let them compete properly.
    refined.sort(key=lambda f: -f.score)
    best = None
    for fix in refined[:max(1, polish_top_k)]:
        polished = polish(fix)
        if best is None or polished.score > best.score:
            best = polished

    # Sharpness from a small window only says the pose is locally best. Re-test
    # it against the whole basemap so the number means what it claims to.
    final_template, final_mask = _prepare_rotated(
        scaled_at(best.gsd_used), best.heading_deg, preprocess_mode,
        keep_mask=refine_use_mask,
    )
    if (final_template.shape[0] <= full_map.shape[0]
            and final_template.shape[1] <= full_map.shape[1]):
        full_score = TemplateMatcher(full_map).match(final_template, final_mask)
        best.sharpness = peak_sharpness(
            full_score, sharpness_radius(final_template.shape))

    best.candidates = [(c[4], c[0]) for c in shortlist]
    return best
