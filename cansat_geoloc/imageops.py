"""Image primitives, with OpenCV when it is installed and Pillow when it is not.

The pipeline only needs four operations - load, resize, rotate, and a couple of
edge filters - so keeping a small backend shim means the prototype runs on a
bare Python install and transparently speeds up once `opencv-python` is there.
"""

import math
from typing import Optional, Tuple

import numpy as np

try:  # pragma: no cover - depends on the machine
    import cv2

    HAS_CV2 = True
except ImportError:  # pragma: no cover
    cv2 = None
    HAS_CV2 = False

from PIL import Image

BACKEND = "opencv" if HAS_CV2 else "pillow"


# --------------------------------------------------------------------- I/O

def imread_gray(path: str) -> np.ndarray:
    """Load an image as float32 grayscale in [0, 1]."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    return arr / 255.0


def imwrite(path: str, image: np.ndarray) -> None:
    """Save a float [0,1] or uint8 array, grayscale or RGB."""
    arr = image
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr).save(path)


def to_gray(image: np.ndarray) -> np.ndarray:
    """Collapse an RGB array to float32 grayscale in [0, 1]."""
    arr = image.astype(np.float32)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        # Rec. 601 luma, the same weights cv2.COLOR_RGB2GRAY uses.
        arr = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if arr.max() > 1.5:  # looks like 0-255 data
        arr = arr / 255.0
    return np.ascontiguousarray(arr, dtype=np.float32)


# ------------------------------------------------------------------ resize

def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resample to an exact pixel size, picking a filter suited to the direction.

    Shrinking uses an area/box filter so that detail is averaged rather than
    point-sampled - this matters a lot here, because a drone frame is usually
    downscaled by a large factor to reach satellite resolution and naive
    nearest-neighbour sampling would alias away the very texture we match on.
    """
    width = max(1, int(round(width)))
    height = max(1, int(round(height)))
    if (width, height) == (image.shape[1], image.shape[0]):
        return image

    shrinking = width * height < image.shape[1] * image.shape[0]
    if HAS_CV2:
        interp = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
        return cv2.resize(image, (width, height), interpolation=interp)

    resample = Image.BOX if shrinking else Image.BICUBIC
    im = Image.fromarray(image.astype(np.float32))
    return np.asarray(im.resize((width, height), resample=resample), dtype=np.float32)


def rescale(image: np.ndarray, factor: float) -> np.ndarray:
    """Resize by a multiplicative factor."""
    if factor <= 0:
        raise ValueError("scale factor must be positive")
    return resize(image, image.shape[1] * factor, image.shape[0] * factor)


# ------------------------------------------------------------------ rotate

def rotate_expand(image: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate about the image centre, growing the canvas to keep every pixel.

    Positive angle is counter-clockwise, matching both cv2.getRotationMatrix2D
    and PIL.Image.rotate.

    Returns (rotated, mask) where mask is True for pixels that came from the
    original image and False for the blank corners the rotation introduces.
    The caller must not let those corners reach the correlator.
    """
    h, w = image.shape[:2]
    if abs(angle_deg % 360.0) < 1e-9:
        return image.copy(), np.ones((h, w), dtype=bool)

    if HAS_CV2:
        center = ((w - 1) / 2.0, (h - 1) / 2.0)
        m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        cos_a, sin_a = abs(m[0, 0]), abs(m[0, 1])
        new_w = int(math.ceil(h * sin_a + w * cos_a))
        new_h = int(math.ceil(h * cos_a + w * sin_a))
        m[0, 2] += (new_w - 1) / 2.0 - center[0]
        m[1, 2] += (new_h - 1) / 2.0 - center[1]
        rotated = cv2.warpAffine(
            image, m, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=0.0
        )
        ones = cv2.warpAffine(
            np.ones((h, w), dtype=np.float32), m, (new_w, new_h),
            flags=cv2.INTER_NEAREST, borderValue=0.0,
        )
        return rotated.astype(np.float32), ones > 0.5

    im = Image.fromarray(image.astype(np.float32))
    rotated = np.asarray(
        im.rotate(angle_deg, resample=Image.BICUBIC, expand=True), dtype=np.float32
    )
    ones = Image.fromarray(np.ones((h, w), dtype=np.float32))
    mask = np.asarray(
        ones.rotate(angle_deg, resample=Image.NEAREST, expand=True), dtype=np.float32
    )
    return rotated, mask > 0.5


def largest_inscribed_rect(w: float, h: float, angle_deg: float) -> Tuple[int, int]:
    """Largest axis-aligned rectangle that fits inside a rotated w x h rectangle.

    Closed-form solution; lets us throw away the blank corners from
    `rotate_expand` by cropping instead of masking, which keeps the correlation
    maths simple and keeps every remaining pixel genuine.
    """
    if w <= 0 or h <= 0:
        return 0, 0
    angle = math.radians(angle_deg % 180.0)
    sin_a, cos_a = abs(math.sin(angle)), abs(math.cos(angle))

    width_is_longer = w >= h
    side_long, side_short = (w, h) if width_is_longer else (h, w)

    if side_short <= 2.0 * sin_a * cos_a * side_long or abs(sin_a - cos_a) < 1e-10:
        # Half-constrained case: the rectangle is limited by the short side.
        x = 0.5 * side_short
        wr, hr = (x / sin_a, x / cos_a) if width_is_longer else (x / cos_a, x / sin_a)
    else:
        cos_2a = cos_a * cos_a - sin_a * sin_a
        wr = (w * cos_a - h * sin_a) / cos_2a
        hr = (h * cos_a - w * sin_a) / cos_2a

    return max(0, int(math.floor(wr))), max(0, int(math.floor(hr)))


def crop_center(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Centre crop. Keeps the geometric centre fixed, which the pipeline relies on."""
    h, w = image.shape[:2]
    width, height = min(int(width), w), min(int(height), h)
    x0 = (w - width) // 2
    y0 = (h - height) // 2
    return image[y0:y0 + height, x0:x0 + width]


# ------------------------------------------------------------- preprocessing

def _convolve3(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Tiny 3x3 correlation with edge replication, used only by the Pillow path."""
    padded = np.pad(image, 1, mode="edge")
    out = np.zeros_like(image, dtype=np.float32)
    for i in range(3):
        for j in range(3):
            k = kernel[i, j]
            if k:
                out += k * padded[i:i + image.shape[0], j:j + image.shape[1]]
    return out


def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude.

    This is the default representation fed to the correlator. Raw brightness
    does not survive the trip between a drone sensor and a satellite mosaic -
    different exposure, white balance, sun angle and season. Edges (field
    boundaries, roads, rooftops, tree lines) do survive, so matching on
    gradient rather than intensity is what makes cross-source matching work.
    """
    if HAS_CV2:
        gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    else:
        kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        gx = _convolve3(image, kx)
        gy = _convolve3(image, kx.T)
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)


def highpass(image: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    """Subtract a blurred copy: removes slow illumination and haze gradients."""
    return (image - gaussian_blur(image, sigma)).astype(np.float32)


def _separable_blur(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """1-D convolution along one axis with edge replication."""
    radius = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (radius, radius)
    padded = np.pad(image, pad, mode="edge")
    out = np.zeros_like(image, dtype=np.float32)
    n = image.shape[axis]
    for i, weight in enumerate(kernel):
        if axis == 0:
            out += weight * padded[i:i + n, :]
        else:
            out += weight * padded[:, i:i + n]
    return out


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur. Pillow's own blur refuses float images, so the fallback
    is a separable convolution done directly in NumPy."""
    if sigma <= 0:
        return image.copy()
    if HAS_CV2:
        return cv2.GaussianBlur(image, (0, 0), sigma)

    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()

    blurred = _separable_blur(image.astype(np.float32), kernel, axis=1)
    return _separable_blur(blurred, kernel, axis=0)


PREPROCESSORS = {
    "gray": lambda img: img,
    "gradient": gradient_magnitude,
    "highpass": highpass,
}


def preprocess(image: np.ndarray, mode: str = "gradient") -> np.ndarray:
    try:
        fn = PREPROCESSORS[mode]
    except KeyError:
        raise ValueError(
            "unknown preprocess mode %r (choose from %s)"
            % (mode, ", ".join(sorted(PREPROCESSORS)))
        )
    return fn(image).astype(np.float32)
