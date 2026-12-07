"""Sliding-window template matching - step 4 of the pipeline.

`match_template` is a drop-in replacement for

    cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED, mask=mask)

computed through FFTs instead of a literal sliding window. Two reasons:

  * A rotated template has blank corners. Those corners must be excluded from
    the statistics or they drag the correlation score towards whatever is dark
    in the basemap. OpenCV's mask support for TM_CCOEFF_NORMED is patchy
    across versions; here masking is built into the formula.
  * Cost is O(N log N) in the map area instead of O(N * M). On a 4000x4000
    basemap with a 600x600 template that is the difference between a few
    seconds and a few minutes, which matters because we sweep several scales.

The masked zero-mean normalised cross-correlation follows Padfield (2012).
"""

from typing import Optional, Tuple

import numpy as np


def _next_fast_len(n: int) -> int:
    """Smallest 5-smooth integer >= n. FFTs of these sizes are the quick ones."""
    if n <= 16:
        return max(1, n)
    best = 2 ** int(np.ceil(np.log2(n)))  # power of two is always an upper bound
    f2 = 1
    while f2 < best:
        f23 = f2
        while f23 < best:
            f235 = f23
            while f235 < n:
                f235 *= 5
            if f235 < best:
                best = f235
            f23 *= 3
            if f23 >= best:
                break
        f2 *= 2
    return best


class TemplateMatcher:
    """Correlates many templates against one fixed image.

    The basemap's forward transforms are the expensive part and they do not
    depend on the template, so they are computed once and reused. That is what
    makes a sweep over several candidate scales affordable.
    """

    def __init__(self, image: np.ndarray):
        img = np.asarray(image, dtype=np.float64)
        if img.ndim != 2:
            raise ValueError("TemplateMatcher works on single-channel 2-D arrays")
        self.image = img
        self._image_sq = img * img
        self._ffts = {}  # padded shape -> (FFT of image, FFT of image^2)

    def _image_ffts(self, sh: int, sw: int):
        key = (sh, sw)
        if key not in self._ffts:
            self._ffts[key] = (
                np.fft.rfft2(self.image, s=key),
                np.fft.rfft2(self._image_sq, s=key),
            )
        return self._ffts[key]

    def match(
        self, template: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Masked zero-mean normalised cross-correlation surface.

        Returns an array of shape (IH - TH + 1, IW - TW + 1) whose value at
        (y, x) scores the template placed with its top-left corner on image
        pixel (x, y). Scores run from -1 to 1; 1 is a perfect match up to
        brightness and contrast.

        That invariance is the point: the drone frame and the satellite tile
        will never share an exposure.
        """
        template = np.asarray(template, dtype=np.float64)
        if template.ndim != 2:
            raise ValueError("template must be a single-channel 2-D array")

        ih, iw = self.image.shape
        th, tw = template.shape
        if th > ih or tw > iw:
            raise ValueError(
                "template (%dx%d) is larger than the search image (%dx%d); "
                "the drone footprint must fit inside the basemap" % (tw, th, iw, ih)
            )

        if mask is None:
            m = np.ones_like(template)
        else:
            m = np.asarray(mask, dtype=np.float64)
            if m.shape != template.shape:
                raise ValueError("mask must have the same shape as the template")
            m = (m > 0.5).astype(np.float64)

        n = m.sum()
        if n < 16:
            raise ValueError("mask leaves too few valid pixels to match on")

        tm = template * m                   # template, blanked outside the mask
        sum_t = tm.sum()
        sum_tt = float((tm * tm).sum())

        sh = _next_fast_len(ih + th - 1)
        sw = _next_fast_len(iw + tw - 1)
        f_img, f_img_sq = self._image_ffts(sh, sw)

        def corr(f_image, kernel):
            fk = np.fft.rfft2(kernel[::-1, ::-1], s=(sh, sw))
            full = np.fft.irfft2(f_image * fk, s=(sh, sw))
            return full[th - 1:ih, tw - 1:iw]

        # Windowed sums over the image, taken under the (moving) mask.
        corr_it = corr(f_img, tm)           # sum(I * T * M)
        sum_i = corr(f_img, m)              # sum(I * M)
        sum_ii = corr(f_img_sq, m)          # sum(I^2 * M)

        numerator = corr_it - sum_i * sum_t / n
        var_i = sum_ii - sum_i * sum_i / n
        var_t = sum_tt - sum_t * sum_t / n

        # A flat template or a flat image window has no correlation to speak of.
        denom = np.sqrt(np.maximum(var_i, 0.0) * max(var_t, 0.0))
        out = np.zeros_like(numerator)
        good = denom > 1e-12
        out[good] = numerator[good] / denom[good]
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def match_template(
    image: np.ndarray,
    template: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """One-shot masked normalised cross-correlation. See TemplateMatcher.match."""
    return TemplateMatcher(image).match(template, mask)


def find_peak(score: np.ndarray, subpixel: bool = True) -> Tuple[float, float, float]:
    """Locate the best match. Returns (x, y, score) in score-surface coordinates.

    With `subpixel`, a parabola is fitted through the peak and its two
    neighbours on each axis. The correlation surface is smooth near a true
    match, so this routinely recovers a fraction of a pixel - worth having
    because one basemap pixel can be half a metre on the ground.
    """
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    peak = float(score[iy, ix])
    x, y = float(ix), float(iy)

    if subpixel:
        if 0 < ix < score.shape[1] - 1:
            left, mid, right = score[iy, ix - 1], score[iy, ix], score[iy, ix + 1]
            den = left - 2.0 * mid + right
            if abs(den) > 1e-12:
                x += np.clip(0.5 * (left - right) / den, -1.0, 1.0)
        if 0 < iy < score.shape[0] - 1:
            up, mid, down = score[iy - 1, ix], score[iy, ix], score[iy + 1, ix]
            den = up - 2.0 * mid + down
            if abs(den) > 1e-12:
                y += np.clip(0.5 * (up - down) / den, -1.0, 1.0)

    return x, y, peak


def sharpness_radius(
    template_shape: Tuple[int, int], fraction: float = 0.1, minimum: int = 10
) -> int:
    """Exclusion radius for `peak_sharpness`, scaled to the template.

    A large template has a correspondingly broad correlation peak - shifting a
    600 px template by 15 px still overlaps itself by 97%. A fixed radius would
    therefore sample the peak's own shoulder and call it the runner-up.
    """
    return max(minimum, int(round(fraction * min(template_shape))))


def peak_sharpness(score: np.ndarray, exclude_radius: int = 10) -> float:
    """Ratio of the best score to the best score well away from it.

    A confident fix has one tall spike. A frame over water, forest or a
    repeating street grid produces a field of near-equal bumps, and this ratio
    is what exposes that - it is a far better reliability signal than the raw
    correlation value, which can sit at 0.9 while being completely wrong.
    """
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    best = float(score[iy, ix])

    masked = score.copy()
    y0, y1 = max(0, iy - exclude_radius), min(score.shape[0], iy + exclude_radius + 1)
    x0, x1 = max(0, ix - exclude_radius), min(score.shape[1], ix + exclude_radius + 1)
    masked[y0:y1, x0:x1] = -np.inf

    if not np.isfinite(masked).any():
        return float("inf")
    runner_up = float(np.max(masked))
    if runner_up <= 0:
        return float("inf") if best > 0 else 1.0
    return best / runner_up
