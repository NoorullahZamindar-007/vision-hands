"""Built-in BGR image effects used by the portal renderer."""

import cv2
import numpy as np

_K2 = np.ones((2, 2), np.uint8)


def _as_bgr(image):
    """Normalise an effect input to a 3-channel uint8 BGR image.

    The effects are public (handportal.EFFECTS), but they disagreed on
    anything that was not already BGR: a grayscale frame crashed most
    of them inside cv2 (or on unpacking cv2.split), a BGRA frame
    crashed edge_mesh/invert_glitch/chromatic while the rest silently
    returned 3 channels, and pixel_mosaic returned the grayscale shape
    unchanged — so render_portal_into_quad then failed compositing a
    2-D result into the BGR frame. Convert once here so every effect
    takes gray/BGRA in and always returns BGR out.
    """
    image = np.asarray(image)
    if image.size == 0:
        raise ValueError("effect image must not be empty.")
    if image.dtype.kind not in "biuf":
        # A string/object frame (or None, which asarray wraps as a 0-d
        # object array) reached clip() below and died with a bare
        # UFuncTypeError/TypeError, and a complex frame silently lost
        # its imaginary part with a ComplexWarning per call. Reject
        # non-real-numeric pixels with the same ValueError as a bad
        # shape instead.
        raise ValueError("effect image must contain numeric pixels.")
    if image.dtype == bool:
        # A boolean mask frame (a thresholded segmentation, say)
        # cast straight to uint8 as 0/1, so every effect rendered
        # it near-black instead of black/white. Scale it to the
        # full range like any other binary image.
        image = image.astype(np.uint8) * 255
    if image.dtype != np.uint8:
        # clip() leaves NaN untouched, and casting NaN to uint8 is
        # undefined (plus a RuntimeWarning per call in the render
        # loop); saturate non-finite pixels like out-of-range ones.
        image = np.clip(
            np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0), 0, 255
        ).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3].copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError("effect image must be grayscale, BGR, or BGRA.")


def thermal(image):
    image = _as_bgr(image)
    return cv2.applyColorMap(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)


def posterize_neon(image):
    image = _as_bgr(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.8, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 1.1, 0, 255)
    boosted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return ((boosted // 64) * 64 + 32).astype(np.uint8)


def edge_mesh(image):
    image = _as_bgr(image)
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 60, 150)
    edges = cv2.dilate(edges, _K2, iterations=1)
    base = np.full_like(image, (20, 20, 20))
    base[edges > 0] = (255, 255, 255)
    return base


def invert_glitch(image):
    image = _as_bgr(image)
    blue, green, red = cv2.split(255 - image)
    return cv2.merge([np.roll(blue, -6, axis=1), green, np.roll(red, 6, axis=1)])


def grayscale_sketch(image):
    image = _as_bgr(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(255 - gray, (21, 21), 0)
    return cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256), cv2.COLOR_GRAY2BGR)


def chromatic(image):
    image = _as_bgr(image)
    blue, green, red = cv2.split(image)
    shifted = cv2.merge([np.roll(blue, -8, axis=1), green, np.roll(red, 8, axis=1)])
    hsv = cv2.cvtColor(shifted, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.25, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def pixel_mosaic(image):
    image = _as_bgr(image)
    height, width = image.shape[:2]
    block = 14
    small = cv2.resize(image, (max(1, width // block), max(1, height // block)), interpolation=cv2.INTER_AREA)
    output = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    seam = np.array([184], np.uint8)
    output[::block, :] = cv2.multiply(output[::block, :], seam, scale=1 / 255)
    output[:, ::block] = cv2.multiply(output[:, ::block], seam, scale=1 / 255)
    return output


def _duotone_lut():
    dark = np.array([32, 24, 90], np.float32)
    light = np.array([255, 196, 64], np.float32)
    amount = np.linspace(0, 1, 256, dtype=np.float32)[:, None]
    return (amount * light + (1 - amount) * dark).astype(np.uint8)


_DUOTONE_LUT = _duotone_lut()


def duotone(image):
    image = _as_bgr(image)
    return _DUOTONE_LUT[cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)]


EFFECTS = [thermal, edge_mesh, posterize_neon, invert_glitch, grayscale_sketch, chromatic, pixel_mosaic, duotone]
EFFECT_NAMES = ["Thermal", "Edge Mesh", "Posterize Neon", "Invert Glitch", "Sketch", "Chromatic", "Pixel Mosaic", "Duotone"]
