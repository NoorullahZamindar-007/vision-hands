"""
Hand Portal Effect Switcher
----------------------------
A portal window is stretched between the INDEX FINGERTIPS of both hands
(each fingertip is one diagonal corner; the box is the axis-aligned
bounding rectangle between the two points). The region inside gets
replaced with a processed version of itself (thermal, edge-mesh,
posterize, chromatic, etc). Pinching (thumb tip + index tip touching) on
EITHER hand cycles to the next effect exactly once per pinch — hold it as
long as you want, it only fires again after you release and pinch again.

Rendering rules that are permanent:
  - The effect content is NEVER perspective-warped. The box's bounding
    region is cropped, processed completely straight/undistorted, pasted
    back, then masked to the portal shape. Any future tilt is handled by
    masking/clipping only.
  - Pinch-to-switch is architecturally separate from the box-building:
    it reads raw thumb/index landmarks directly and uses an armed/disarmed
    edge-trigger (no time-based cooldown).

Visuals: feathered portal edge, pulsing rim-glow, corner bracket accents,
energy particles, cinematic vignette, and a designed HUD with an animated
effect label, FPS display, and controls hint.

Controls:
  q            - quit
  s            - screenshot (incrementing filename)
  1..8         - jump directly to a specific effect
  +/-          - adjust pinch sensitivity (threshold printed to console)
  r            - reset pinch sensitivity to the startup defaults
  f            - toggle fullscreen
  d            - toggle downscaled hand detection (faster, but slightly
                 less accurate; off by default)
  v            - toggle vignette
  Pinch        - cycle effect (thumb + index touch, either hand, once per pinch)
"""

import atexit
import math
import os
import random
import re
import subprocess
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from handportal import config
from handportal.cli import parse_args
from handportal.effects import EFFECT_NAMES, EFFECTS, _as_bgr
from handportal.gestures import PinchTrigger
from handportal.gestures import pinch_distance as gesture_pinch_distance
from handportal.model import ensure_model

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False
    Image = ImageDraw = ImageFont = None

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
# App defaults are single-sourced from handportal.config; main() then
# overwrites them from the parsed CLI arguments at startup.
CAM_INDEX = config.CAM_INDEX
FRAME_W, FRAME_H = config.FRAME_W, config.FRAME_H

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Landmark indices we care about
THUMB_TIP = 4
INDEX_TIP = 8

# ---- Theme (BGR) -----------------------------------------------------
ACCENT         = (255, 170, 64)    # electric cyan
ACCENT_VIOLET  = (230, 70, 190)    # violet, for the slow color pulse
TEXT_HI        = (240, 244, 248)   # near-white
TEXT_LO        = (150, 160, 175)   # muted slate
PANEL_FILL     = (24, 26, 38)      # HUD panel background
PANEL_EDGE     = (58, 78, 100)     # HUD panel hairline

# ---- Transitions -----------------------------------------------------
CROSSFADE_S    = 0.22    # effect crossfade duration (seconds)
PORTAL_FADE_S  = 0.30    # portal fade in/out time constant
LABEL_ANIM_S   = 0.30    # effect-name label slide/fade duration

# ---- HUD ---------------------------------------------------------------
HINT_SHOW_S    = 5.0     # controls hint stays visible for this long...
HINT_FADE_S    = 1.5     # ...then fades out over this many seconds

# ---- Portal glow -----------------------------------------------------
GLOW_PAD       = 26      # how far the glow extends beyond the box edge
GLOW_SIGMA     = 9.0     # bloom softness

# ---- Particles -------------------------------------------------------
MAX_PARTICLES  = 150

# ---- Window / performance --------------------------------------------
FULLSCREEN       = config.FULLSCREEN        # open fullscreen (toggle with 'f' at runtime)
DETECT_DOWNSCALE = config.DETECT_DOWNSCALE  # toggle with 'd' at runtime (off = max accuracy)
VIGNETTE         = config.VIGNETTE         # toggle with 'v' at runtime


def _parse_resolution_token(token):
    """Parse a "1920x1080"-style token to (width, height), or None.

    The xrandr/xdpyinfo branches below used to int() both halves
    directly: an interlaced mode name ("1920x1080i", a real xrandr
    mode) raised ValueError and aborted the whole probe instead of
    moving on to the next line, and a "0x0" report was accepted even
    though the tkinter branch already rejects non-positive sizes —
    (0, 0) is a truthy tuple, so main() seeded the fullscreen window
    target with it and the fill/aspect logic ran on a size that does
    not exist. Take the leading WxH and require both halves positive.
    """
    if not isinstance(token, str):
        return None
    # Cap each half at 5 digits before int(): a garbled probe line with
    # thousands of digits raised ValueError from Python's int-string
    # limit and aborted the probe, and an absurd-but-parseable size
    # (999999999x999999999) seeded the fullscreen window target with a
    # size no display has. No real mode exceeds 16384 in either half.
    match = re.match(r"(\d{1,5})x(\d{1,5})(?!\d)", token)
    if match is None:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    if 0 < width <= 16384 and 0 < height <= 16384:
        return (width, height)
    return None


def _detect_screen_resolution():
    """Best-effort screen resolution via multiple fallbacks (Linux/macOS/Win).
    Returns (width, height) or None."""
    # 1. tkinter — works on most desktops and is in the stdlib
    try:
        import tkinter as _tk
        _root = _tk.Tk()
        _root.withdraw()
        sw, sh = _root.winfo_screenwidth(), _root.winfo_screenheight()
        _root.destroy()
        if sw > 0 and sh > 0:
            return (sw, sh)
    except Exception:
        pass
    # 2. xrandr (Linux/X11)
    try:
        out = subprocess.check_output(["xrandr"], stderr=subprocess.DEVNULL, timeout=3).decode()
        for line in out.splitlines():
            if "*" in line:  # the line with the asterisk is the current mode
                # e.g. "1920x1080" (or "1920x1080i" for an interlaced
                # mode); an unusable token skips to the next mode line
                # instead of aborting the probe.
                resolution = _parse_resolution_token(line.split()[0])
                if resolution is not None:
                    return resolution
    except Exception:
        pass
    # 3. xdpyinfo (Linux/X11)
    try:
        out = subprocess.check_output(["xdpyinfo"], stderr=subprocess.DEVNULL, timeout=3).decode()
        for line in out.splitlines():
            if "dimensions:" in line:
                # e.g. "  dimensions:    1920x1080 pixels ..."
                resolution = _parse_resolution_token(line.split()[1])
                if resolution is not None:
                    return resolution
    except Exception:
        pass
    # 4. Hard fallback — common 16:9 resolution
    return (1920, 1080)


def ensure_model_downloaded():
    """Compatibility wrapper around the verified, atomic downloader."""
    return ensure_model(MODEL_PATH)


def _capture_dimension(value):
    """Coerce a cap.get() frame dimension to an int, or 0 if unknown.

    VideoCapture.get returns a float; a backend that does not know
    the frame size reports 0 or -1, but some report NaN (or inf) —
    and int() on those raised ValueError/OverflowError, crashing
    startup before the fallback camera modes below were ever tried.
    Report 0 instead, which the mode check already treats as
    "not the requested size" and moves on to the next mode.
    """
    if isinstance(value, bool):
        return 0
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    # A finite-but-absurd report (1e30 from a broken backend) int()ed
    # to a 31-digit "dimension" that flowed into mode comparisons and
    # the startup log; no camera mode exceeds 8K, so treat anything
    # past that as unknown like NaN/inf. The negative side had the
    # same hole: -1e30 int()ed to a 31-digit negative "dimension" in
    # the log. -1 itself stays -1 (existing tests and the mode check
    # rely on it reading as "not the requested size"), but anything
    # below that sentinel is unknown, not a size.
    if not math.isfinite(value) or value > 7680 or value < -1:
        return 0
    return int(value)


def _as_bgr_frame(frame):
    """Normalise a camera frame to 3-channel BGR, or None if unusable.

    Most webcams deliver BGR, but some backends (IR/grayscale cameras,
    virtual cameras) deliver a single channel or BGRA. The render
    pipeline assumes BGR throughout: a BGRA frame died in the vignette
    multiply and a grayscale frame died compositing the HUD/portal, so
    convert once at capture. An empty frame (a backend reporting
    success with no pixels while the camera disconnects) is unusable
    the same way a failed read is.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    # Delegate to the effects' normaliser: this copy only handled
    # uint8, so a bool/int32 grayscale frame crashed cvtColor with a
    # bare cv2.error (killing the capture loop instead of reading as
    # an unusable frame), and a bool/float/uint16 BGR frame passed
    # through untouched to break (or render near-black in) the
    # downstream pipeline. _as_bgr scales/clips those to uint8 BGR
    # and raises ValueError for anything truly unusable.
    try:
        return _as_bgr(frame)
    except (ValueError, cv2.error):
        return None


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------
def landmark_px(landmark, w, h):
    return np.array([landmark.x * w, landmark.y * h], dtype=np.float32)


def dist(a, b):
    return float(np.linalg.norm(a - b))


class QuadSmoother:
    """
    Exponential moving average smoother for the 4 quad points, to remove
    frame-to-frame jitter from raw MediaPipe landmarks. Lower `alpha` =
    smoother but more lag; higher `alpha` = snappier but more jitter.
    Handles hand-count changes gracefully by resetting state.
    """
    def __init__(self, alpha=0.35):
        # The smoother is only meaningful for 0 < alpha <= 1: an alpha
        # of 0 froze the quad at its first value forever, an alpha
        # above 1 overshot the target (a negative one moved it away
        # from it), and a non-number crashed the update with a bare
        # UFuncTypeError. Reject anything else at construction instead
        # of silently mis-smoothing.
        try:
            alpha = float(alpha)
        except (TypeError, ValueError, OverflowError) as exc:
            # OverflowError: float(10**400) — a huge-int alpha escaped
            # as a bare OverflowError, not this ValueError (the gesture
            # helpers already guard this; the portal ones did not).
            raise ValueError("QuadSmoother alpha must be a number in (0, 1].") from exc
        if not 0 < alpha <= 1:
            raise ValueError("QuadSmoother alpha must be a number in (0, 1].")
        self.alpha = alpha
        self.smoothed = None

    def update(self, quad_pts):
        # A quad handed in as a plain list of points (from JSON, or a
        # caller building one by hand) used to pass the finite check
        # and then crash on the next frame: a list has no .shape, so
        # the shape comparison raised AttributeError and killed the
        # render loop. Normalise to an array up front; a value that
        # is not a quad at all is dropped like a non-finite frame.
        try:
            quad_pts = np.asarray(quad_pts, dtype=np.float32)
        except (TypeError, ValueError, OverflowError):
            return self.smoothed
        # A value that parses as an array but is not a quad at all (a
        # scalar, a 2-point list, a 3-D array) used to be stored as the
        # smoothed quad and returned as if it were one: the shape
        # comparison below only guarded the EMA step, so the bad value
        # survived until _as_quad dropped it downstream. Drop it here
        # like a non-finite frame instead.
        if quad_pts.shape != (4, 2):
            return self.smoothed
        # A glitchy landmark (NaN/inf) makes the quad non-finite; the
        # EMA below would store it and stay NaN forever (0.35*x +
        # 0.65*nan == nan), so the portal could never recover. Drop
        # the bad frame and keep the last good quad instead.
        if not np.isfinite(quad_pts).all():
            return self.smoothed
        if self.smoothed is None or self.smoothed.shape != quad_pts.shape:
            self.smoothed = quad_pts.copy()
        else:
            self.smoothed = self.alpha * quad_pts + (1 - self.alpha) * self.smoothed
        return self.smoothed

    def reset(self):
        self.smoothed = None


def build_quad_from_index_fingers(hand_a, hand_b, w, h):
    """
    Rectangle box driven ONLY by index fingertip of each hand (no thumb).
    Matches the reference: one index fingertip is the top corner, the
    other is the opposite (diagonal) bottom corner — like dragging a
    selection box between two diagonal points. The box is simply the
    axis-aligned bounding rectangle of those two points.

    Whichever hand happens to be higher (smaller y) forms the top corner
    on its own side (left or right, whichever x it's on); the other hand
    forms the opposite corner automatically since it's just a bounding box.

    Returns points ordered TL, TR, BR, BL for consistent use downstream,
    or None when a fingertip landmark is non-finite (a glitchy frame):
    a NaN tip would make math.floor raise in the render and poison the
    quad smoother, so the frame is dropped instead of rendered.
    """
    # A hand list shorter than INDEX_TIP (or a landmark without .x/.y,
    # or a non-numeric coordinate) used to raise IndexError/AttributeError
    # here and kill the render loop; drop the frame like a non-finite
    # landmark instead. A dict-style hand without int keys raises
    # KeyError the same way, so it is dropped too.
    try:
        tip_a = landmark_px(hand_a[INDEX_TIP], w, h)
        tip_b = landmark_px(hand_b[INDEX_TIP], w, h)
    except (IndexError, AttributeError, TypeError, ValueError, KeyError, OverflowError):
        return None

    if not np.isfinite(tip_a).all() or not np.isfinite(tip_b).all():
        return None

    x_min, x_max = sorted([tip_a[0], tip_b[0]])
    y_min, y_max = sorted([tip_a[1], tip_b[1]])

    # small floor so the box doesn't collapse to a sliver if hands are
    # briefly at the same height
    if (y_max - y_min) < 20:
        mid = (y_max + y_min) / 2
        y_min, y_max = mid - 10, mid + 10
    if (x_max - x_min) < 20:
        mid = (x_max + x_min) / 2
        x_min, x_max = mid - 10, mid + 10

    tl = np.array([x_min, y_min], dtype=np.float32)
    tr = np.array([x_max, y_min], dtype=np.float32)
    br = np.array([x_max, y_max], dtype=np.float32)
    bl = np.array([x_min, y_max], dtype=np.float32)

    return np.array([tl, tr, br, bl], dtype=np.float32)


# ----------------------------------------------------------------------
# Small color helpers
# ----------------------------------------------------------------------
def _dim(color, f):
    """Scale a BGR color toward black by factor f (0..1)."""
    # An infinite/NaN channel (or factor) used to crash int(round(...))
    # with OverflowError/ValueError and kill the render loop — the
    # glow/HUD colors already saturate via _clamped_color, but the
    # corner accents and particles reach the frame through here.
    factor = _clamped_number(f, 0.0, 0.0, 1.0)
    return tuple(int(round(c * factor)) for c in _clamped_color(color))


def _lerp_color(c1, c2, t):
    # The one color helper that did not saturate: a t outside 0..1
    # extrapolated channels past 255 (t=2 gave (510, 510, 510), which
    # cv2 then wrapped/clipped unpredictably in the glow), a NaN t
    # crashed int(round(nan)) and killed the render loop, and a
    # mismatched-length color raised from zip(strict=True). Clamp t
    # and both endpoints like _dim/_pil_rgb already do (see
    # _clamped_number/_clamped_color below).
    t = _clamped_number(t, 0.0, 0.0, 1.0)
    start = _clamped_color(c1)
    end = _clamped_color(c2)
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(start, end, strict=True))


def _pil_rgb(color, a=255):
    """BGR -> PIL RGBA fill tuple."""
    # A channel above 255 used to reach Pillow as-is and raise
    # ValueError from the draw call, killing the render loop; saturate
    # each channel first (see _clamped_color) so an over-bright accent
    # renders at full strength instead of crashing.
    color = _clamped_color(color)
    # The alpha had the same hole the channels did: an out-of-range
    # value (300, or -5 from an over-run animation) reached Pillow as
    # an invalid RGBA tuple, and a non-numeric alpha crashed int()
    # with a bare TypeError. Saturate it like the other render
    # parameters, falling back to fully opaque for a non-numeric value.
    a = int(_clamped_number(a, 255, 0, 255))
    return (int(color[2]), int(color[1]), int(color[0]), a)


def _clamped_number(value, default, lo, hi):
    """Coerce a render parameter to a float in [lo, hi], or its default.

    The render functions already clamp out-of-range numbers; a
    non-numeric value (a stray string from a caller passing raw config,
    for example) used to escape max()/float() as a bare TypeError or
    ValueError and kill the render loop, so fall back to the default
    the caller would have used instead. NaN is not a number either.
    """
    try:
        number = float(value)
    except OverflowError:
        # float(10**400): a huge int is still a number, just far
        # outside [lo, hi], so saturate to the nearer bound like an
        # infinite value does below instead of crashing the loop.
        return hi if value > 0 else lo
    except (TypeError, ValueError):
        return default
    if number != number:
        return default
    return max(lo, min(hi, number))


def _channel(value):
    try:
        return float(value)
    except OverflowError:
        return 255.0 if value > 0 else 0.0


def _clamped_color(color, default=ACCENT):
    """Coerce a BGR color to three ints in 0..255, or the default.

    A channel above 255 wrapped uint8 on the np.array(..., dtype=
    np.uint8) conversion in draw_portal_glow (300 became 44, -5 became
    251), so an over-bright glow color silently rendered as the wrong
    color — and NumPy warns that out-of-bound conversion will raise in
    a future version. Saturate each channel like the other render
    parameters, and fall back to the default for a value that is not a
    color at all instead of crashing on float()/int() (see
    _clamped_number).
    """
    try:
        values = tuple(
            # float(10**400) raises OverflowError: a huge-int channel
            # saturates to full/zero strength like 999/-5 do below.
            _channel(c) for c in color
        )
    except (TypeError, ValueError):
        return default
    if len(values) != 3 or any(v != v for v in values):
        return default
    # Saturate before int(): int(round(inf)) raises OverflowError, so an
    # infinite channel crashed the render loop instead of clamping to
    # full strength like 999 does.
    return tuple(int(round(max(0.0, min(255.0, v)))) for v in values)


# ----------------------------------------------------------------------
# Portal rendering
# ----------------------------------------------------------------------
FEATHER_PX = 8   # mask edge softened by a few pixels (blend margin)
FEATHER_SIGMA = 2.0  # Gaussian sigma of the feather


def _as_quad(quad_pts):
    """Normalise a quad to a finite (4, 2) float32 array, or None.

    The smoother already normalises list quads, but these render
    functions are public too: a plain list of points (from JSON, or a
    caller building one by hand) used to crash on quad_pts[:, 0] with
    TypeError, and a NaN point made math.floor raise ValueError, so
    one bad quad killed the render loop. A value that is not a quad
    at all is dropped like a non-finite frame.
    """
    try:
        quad = np.asarray(quad_pts, dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: a huge-int coordinate (10**400) cannot convert
        # to float32; drop the quad like a non-finite one.
        return None
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        return None
    # A finite coordinate can still sit far outside int32 (1e30 from
    # a caller scaling landmarks wrong): draw_corner_accents handed
    # it to cv2.circle, which raised cv2.error and killed the render
    # loop, and the mask code's astype(np.int32) wrapped it to a
    # negative point (with a RuntimeWarning) so the portal mask was
    # drawn from a corner that was never there. Saturate coordinates
    # well past any real frame (the window fill already caps at
    # 32768) but inside int32, so off-frame corners stay off-frame
    # and every downstream cv2 call sees a drawable point.
    return np.clip(quad, -(2**30), 2**30)


def _as_effect_output(output, crop_shape):
    """Normalise an effect result to a BGR image of the crop, or None.

    See render_portal_into_quad: anything that is not a same-size
    grayscale/BGR/BGRA image is dropped rather than crashing the
    composite. _as_bgr does the conversion/saturation and raises
    ValueError for empty or non-numeric output.
    """
    try:
        image = _as_bgr(output)
    except (TypeError, ValueError):
        return None
    return image if image.shape == crop_shape else None


def render_portal_into_quad(frame, effect_fn, quad_pts,
                            prev_effect_fn=None, blend=1.0, alpha=1.0):
    """
    Composite `effect_fn` output inside the quad region.

    Deliberately does NOT use cv2.warpPerspective on the processed image
    (that was the cause of the old squished/distorted-face look). The box's
    bounding region is cropped, the effect is applied to that crop COMPLETELY
    UNWARPED/UNDISTORTED, the result is pasted back at the same position and
    masked to the quad's shape. This rule is permanent — never warp the
    processed pixels, even if the box is ever tilted.

    New vs the original version:
      - The crop is inflated by FEATHER_PX so the feathered mask band falls
        INSIDE the crop (a blur clamped at the crop boundary would kill the
        soft edge for axis-aligned boxes). The mask is Gaussian-softened a
        few pixels, so the portal blends into the frame instead of a
        razor-hard cutout.
      - `prev_effect_fn` + `blend` crossfade between the old and new effect
        during a switch (blend = weight of `effect_fn`, 0..1).
      - `alpha` (0..1) gates the whole composite, used for the portal
        fade-in / fade-out.
      - The composite is pure uint8 OpenCV math (no slow fancy indexing).

    Edits `frame` in place.
    """
    # A negative alpha wrapped uint8 (alpha=-0.5 rendered the portal
    # half-visible instead of hidden); saturate to 0..1 like the other
    # render parameters, and fall back to fully visible for a
    # non-numeric value instead of crashing on max() (see
    # _clamped_number). Values above 1 already behaved as opaque
    # because the scaling below is skipped for alpha >= 1.
    alpha = _clamped_number(alpha, 1.0, 0.0, 1.0)
    # Same for the crossfade weight: addWeighted saturates instead of
    # erroring, so blend=1.5 overshot the new effect to white and
    # blend=-0.5 undershot the old one to black. It is 0..1 in the
    # main loop, but the parameter is public, so clamp it here like
    # alpha rather than trusting every caller.
    blend = _clamped_number(blend, 1.0, 0.0, 1.0)
    quad_pts = _as_quad(quad_pts)
    if quad_pts is None:
        return
    h, w = frame.shape[:2]
    x_min = max(int(math.floor(np.min(quad_pts[:, 0]))) - FEATHER_PX, 0)
    x_max = min(int(math.ceil(np.max(quad_pts[:, 0]))) + FEATHER_PX, w)
    y_min = max(int(math.floor(np.min(quad_pts[:, 1]))) - FEATHER_PX, 0)
    y_max = min(int(math.ceil(np.max(quad_pts[:, 1]))) + FEATHER_PX, h)

    if x_max - x_min < 5 or y_max - y_min < 5:
        return

    # crop is a view — every effect returns a fresh array, never writes input
    crop = frame[y_min:y_max, x_min:x_max]
    # The built-in effects always return a same-size BGR uint8 image,
    # but a custom effect that returns the wrong shape, None, a plain
    # list, or a BGRA frame used to die inside the cv2 blend below
    # with a bare cv2.error, and an int16/float result wrapped uint8
    # (300 rendered as 44). Normalise the output like the effects
    # normalise their input (gray/BGRA in, saturated BGR out); an
    # output that is not an image of the crop at all drops this
    # frame's portal instead of killing the render loop.
    processed = _as_effect_output(effect_fn(crop), crop.shape)
    if processed is None:
        return
    if prev_effect_fn is not None:
        prev = _as_effect_output(prev_effect_fn(crop), crop.shape)
        # A malformed previous effect only loses the crossfade; the
        # new effect still renders on its own.
        if prev is not None:
            processed = cv2.addWeighted(processed, float(blend), prev, 1.0 - float(blend), 0)

    # feathered mask: fill the quad shape, then soften the edge a few px
    rh, rw = y_max - y_min, x_max - x_min
    mask = np.zeros((rh, rw), dtype=np.uint8)
    local = quad_pts.astype(np.float32) - np.array([x_min, y_min], dtype=np.float32)
    cv2.fillConvexPoly(mask, local.astype(np.int32), 255)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=FEATHER_SIGMA)

    if alpha < 1.0:
        # scale the whole mask by the portal alpha (uint8 fast path)
        mask = cv2.multiply(mask, np.array([int(round(255 * alpha))], dtype=np.uint8),
                            scale=1.0 / 255.0)

    # masked blend in uint8 arithmetic (alpha = mask/255)
    mask3 = cv2.merge([mask, mask, mask])
    region = frame[y_min:y_max, x_min:x_max]
    out = cv2.add(cv2.multiply(processed, mask3, scale=1.0 / 255.0),
                  cv2.multiply(region, 255 - mask3, scale=1.0 / 255.0))
    frame[y_min:y_max, x_min:x_max] = out


def draw_portal_glow(frame, quad_pts, color, intensity):
    """
    Soft additive rim-glow around the portal edge: a wide Gaussian halo
    plus a thin bright DoG "core" band hugging the outline. No hard
    outline is drawn — this reads as an energy window, not a border.
    `intensity` 0..1 scales the bloom.
    """
    # An intensity above 1 wrapped uint8 (1.004 -> 256 -> 0 made the
    # glow vanish, 1.5 came back dimmer than full); saturate to 0..1,
    # and fall back to full intensity for a non-numeric value instead
    # of crashing on max() (see _clamped_number).
    intensity = _clamped_number(intensity, 1.0, 0.0, 1.0)
    quad_pts = _as_quad(quad_pts)
    if quad_pts is None:
        return
    h, w = frame.shape[:2]
    x_min = max(int(math.floor(np.min(quad_pts[:, 0]))) - GLOW_PAD, 0)
    x_max = min(int(math.ceil(np.max(quad_pts[:, 0]))) + GLOW_PAD, w)
    y_min = max(int(math.floor(np.min(quad_pts[:, 1]))) - GLOW_PAD, 0)
    y_max = min(int(math.ceil(np.max(quad_pts[:, 1]))) + GLOW_PAD, h)

    if x_max - x_min < 5 or y_max - y_min < 5:
        return

    rw, rh = x_max - x_min, y_max - y_min
    local = quad_pts.astype(np.float32) - np.array([x_min, y_min], dtype=np.float32)
    fill = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillConvexPoly(fill, local.astype(np.int32), 255)

    # Wide bloom computed at 1/4 scale (same physical radius, ~1/16 the cost),
    # then upsampled. rim = blur(fill) - fill = soft glow OUTSIDE the edge;
    # core = a DoG of that = a thin bright band hugging the outline.
    ds = 0.25
    sw, sh = max(1, int(round(rw * ds))), max(1, int(round(rh * ds)))
    small = cv2.resize(fill, (sw, sh), interpolation=cv2.INTER_AREA)
    halo_s = cv2.GaussianBlur(small, (0, 0), sigmaX=max(1.0, GLOW_SIGMA * ds))
    rim_s = cv2.subtract(halo_s, small)
    core_s = cv2.subtract(rim_s, cv2.GaussianBlur(rim_s, (0, 0), sigmaX=1.3))
    rim = cv2.resize(rim_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
    core = cv2.resize(core_s, (rw, rh), interpolation=cv2.INTER_LINEAR)

    # tint in uint8 arithmetic (avoids float64 promotion) and additively blend
    # A channel above 255 wrapped uint8 here (300 became 44), so an
    # over-bright glow color silently rendered as the wrong color;
    # saturate each channel like intensity above, and fall back to the
    # accent for a value that is not a color at all instead of crashing
    # on the conversion (see _clamped_color).
    col = np.array(_clamped_color(color), dtype=np.uint8)
    rim3 = cv2.multiply(cv2.merge([rim, rim, rim]), col, scale=1.0 / 255.0)
    core3 = cv2.multiply(cv2.merge([core, core, core]), col, scale=1.0 / 255.0)
    glow = cv2.addWeighted(rim3, 0.55, core3, 1.0, 0)
    glow = cv2.multiply(glow, np.array([max(1, int(round(255 * intensity)))] * 3, np.uint8),
                        scale=1.0 / 255.0)

    frame[y_min:y_max, x_min:x_max] = cv2.add(frame[y_min:y_max, x_min:x_max], glow)


def draw_corner_accents(frame, quad_pts, color, t, alpha=1.0, length=16):
    """
    Minimal AR-target style corner brackets at each of the 4 corners,
    oriented toward the box center, with a gentle per-corner shimmer.
    `alpha` fades them with the portal.
    """
    # Like the other render parameters, saturate to 0..1 and fall back
    # to fully opaque for a non-numeric value instead of crashing in
    # the bracket-length math below (see _clamped_number).
    alpha = _clamped_number(alpha, 1.0, 0.0, 1.0)
    # `t` and `length` had the same hole alpha did: a NaN/non-numeric
    # time crashed math.sin/int() and a non-numeric length crashed the
    # bracket math, killing the render loop. Fall back to t=0 and the
    # default length, and clamp the length like the other parameters.
    try:
        t = float(t)
    except (TypeError, ValueError, OverflowError):
        t = 0.0
    if not math.isfinite(t):
        t = 0.0
    length = _clamped_number(length, 16, 0.0, 4096.0)
    quad_pts = _as_quad(quad_pts)
    if quad_pts is None:
        return
    cx = float(np.mean(quad_pts[:, 0]))
    cy = float(np.mean(quad_pts[:, 1]))
    for i, pt in enumerate(quad_pts):
        x, y = int(round(pt[0])), int(round(pt[1]))
        dx = 1 if x < cx else -1
        dy = 1 if y < cy else -1
        shimmer = 0.78 + 0.22 * math.sin(t * 3.1 + i * 1.7)
        L = int(length * shimmer * alpha)
        if L < 3:
            continue
        # soft halo dot behind each bracket
        cv2.circle(frame, (x, y), 5, _dim(color, 0.30 * alpha), -1, cv2.LINE_AA)
        # crisp brackets
        cv2.line(frame, (x, y), (x + dx * L, y), _dim(color, 0.92 * alpha), 2, cv2.LINE_AA)
        cv2.line(frame, (x, y), (x, y + dy * L), _dim(color, 0.92 * alpha), 2, cv2.LINE_AA)


# ----------------------------------------------------------------------
# Particles (pure decoration — never touches box/mask logic)
# ----------------------------------------------------------------------
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "size")

    def __init__(self, x, y, vx, vy, life, size):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max_life = life
        self.size = size


def spawn_particles(particles, quad_pts, count):
    if len(particles) >= MAX_PARTICLES:
        return
    # The render functions above normalise the quad first; spawn did
    # not, so a malformed quad (None, a short list, a NaN point) raised
    # IndexError/TypeError here and killed the render loop, even though
    # the portal itself was already dropped for that frame. Spawn
    # nothing instead; the next good frame spawns again.
    corners = _as_quad(quad_pts)
    if corners is None:
        return
    # A non-integer count (2.5 from a scaled spawn rate, or a stray
    # string) used to crash range()/min() and kill the render loop;
    # truncate a numeric count and spawn nothing for a non-numeric one.
    try:
        count = int(count)
    except (TypeError, ValueError, OverflowError):
        return
    # The cap was only checked before the loop, so spawning 10 with
    # 149 alive left 159 particles — MAX_PARTICLES did not actually
    # bound the per-frame draw cost it exists to bound. Spawn only
    # into the remaining slots (a negative count spawns nothing).
    for _ in range(min(count, MAX_PARTICLES - len(particles))):
        c = corners[random.randrange(4)]
        ang = random.uniform(0, 2 * math.pi)
        spd = random.uniform(16, 70)
        particles.append(Particle(
            float(c[0]), float(c[1]),
            math.cos(ang) * spd, math.sin(ang) * spd,
            random.uniform(0.45, 1.0),
            random.uniform(0.25, 0.5)))


def _finite_number(value):
    """Coerce a particle field to a finite float, or None if unusable."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def update_particles(particles, dt):
    # A negative dt (a caller passing wall-clock time across an
    # adjustment) used to grow particle life and accelerate them
    # (drag > 1); time never runs backwards in the loop, so clamp it
    # and leave the particles untouched for that step. A non-numeric
    # or non-finite dt crashed max() (or expired every particle at
    # once for inf), so it leaves them untouched the same way.
    try:
        dt = float(dt)
    except (TypeError, ValueError, OverflowError):
        dt = 0.0
    if not math.isfinite(dt):
        dt = 0.0
    dt = max(0.0, dt)
    drag = math.exp(-1.8 * dt)
    alive = []
    for p in particles:
        # A particle with a non-finite/non-numeric life never expired
        # (nan <= 0 is False), so it drifted forever until its
        # position overflowed to inf and crashed draw_particles; a
        # non-finite position/velocity poisoned it the same way.
        # Drop such a particle like an expired one. An entry that is
        # not a particle at all (None, a dict, a partial object with
        # no life/x/y/vx/vy) raised AttributeError on the field access
        # itself, before _finite_number could drop it — read the
        # fields with getattr so a missing one drops the same way,
        # and an immutable particle-like entry (a namedtuple) drops
        # instead of raising on the write-back below.
        fields = [
            _finite_number(getattr(p, name, None))
            for name in ("life", "x", "y", "vx", "vy")
        ]
        if any(v is None for v in fields):
            continue
        try:
            p.life, p.x, p.y, p.vx, p.vy = fields
        except (AttributeError, TypeError):
            continue
        p.life -= dt
        if p.life <= 0:
            continue
        p.x += p.vx * dt
        p.y += p.vy * dt
        p.vx *= drag
        p.vy *= drag
        if not (math.isfinite(p.x) and math.isfinite(p.y)):
            continue
        alive.append(p)
    return alive


def draw_particles(frame, particles, color):
    for p in particles:
        # A non-finite/non-numeric centre or size used to crash int()
        # (or cv2.circle, for a finite centre/size past int32) and
        # kill the render loop over pure decoration; skip that
        # particle and saturate the rest like the quad coordinates.
        # An entry missing the fields entirely (None, a partial
        # object) raised AttributeError on access, before the check
        # could skip it — getattr, as in update_particles.
        x = _finite_number(getattr(p, "x", None))
        y = _finite_number(getattr(p, "y", None))
        size = _finite_number(getattr(p, "size", None))
        if x is None or y is None or size is None:
            continue
        # A particle with max_life 0 used to raise ZeroDivisionError
        # here; it has no life left to show, so draw it fully faded.
        # The same goes for a non-finite/non-positive max_life or a
        # non-finite life, and the fade ratio saturates to 0..1.
        life = _finite_number(getattr(p, "life", None))
        max_life = _finite_number(getattr(p, "max_life", None))
        if life is None or max_life is None or max_life <= 0:
            a = 0.0
        else:
            a = max(0.0, min(1.0, life / max_life))
        # Clamp size before scaling: a finite-but-huge size overflowed
        # the product to inf, and round(inf) raised OverflowError.
        r = max(1, min(4096, int(round(max(0.0, min(size, 4096.0)) * (2.2 + 3.0 * a)))))
        center = (int(max(-(2**30), min(2**30, round(x)))),
                  int(max(-(2**30), min(2**30, round(y)))))
        cv2.circle(frame, center, r, _dim(color, 0.65 * a), -1, cv2.LINE_AA)


# ----------------------------------------------------------------------
# Vignette
# ----------------------------------------------------------------------
def make_vignette_layer(w, h, strength=0.30, inner=0.45):
    """Pre-computed radial vignette as a uint8 BGR layer (0 = black)."""
    # The dimensions went straight into np.mgrid: a string/None size
    # died with a bare AttributeError ("'tuple' object has no
    # attribute 'step'"), a negative one with "negative dimensions
    # are not allowed", a float 10.5 silently built an 11-wide layer
    # that then failed to broadcast against the frame, and an absurd
    # size tried to allocate the full layer as float32 grids (the
    # CLI caps frames at 8K for exactly this allocation). Reject
    # anything that is not a plausible frame size up front.
    dims = []
    for value in (w, h):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("vignette width and height must be positive integers.")
        if isinstance(value, float) and (
            not math.isfinite(value) or int(value) != value
        ):
            raise ValueError("vignette width and height must be positive integers.")
        dims.append(int(value))
    w, h = dims
    if not (0 < w <= 7680 and 0 < h <= 4320):
        raise ValueError("vignette width and height must be at most 7680x4320.")
    # A strength above 1 drives the layer below zero, which wraps uint8
    # (the corners came back mid-grey instead of black); saturate to
    # 0..1 like the other render parameters, and fall back to the
    # defaults for a non-numeric value instead of crashing on max()/
    # float() (see _clamped_number).
    strength = _clamped_number(strength, 0.30, 0.0, 1.0)
    # `inner` is the normalized radius where the darkening starts and
    # the falloff runs to a fixed outer radius of 1.6: a negative inner
    # darkened even the centre, and inner >= 1.6 divided by zero (no
    # vignette at all, plus a RuntimeWarning) or, past 1.6, darkened
    # the whole frame uniformly. Clamp it to the range where the
    # falloff is well-defined.
    inner = _clamped_number(inner, 0.45, 0.0, 1.5)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1)) * 2.0 - 1.0
    ny = (yy / max(h - 1, 1)) * 2.0 - 1.0
    d = np.sqrt(nx * nx + ny * ny)
    t = np.clip((d - inner) / (1.6 - inner), 0.0, 1.0)
    v = 1.0 - strength * t * t
    layer = np.stack([v] * 3, axis=-1)
    return (layer * 255.0).astype(np.uint8)


# ----------------------------------------------------------------------
# Pinch detection (completely independent of the box-building system)
# ----------------------------------------------------------------------
def pinch_distance(hand_landmarks_list, w=None, h=None):
    """Returns normalized thumb-index distance for one hand.

    w/h give the frame aspect so the distance is isotropic (see
    handportal.gestures.normalized_distance); without them the old
    per-axis-normalized distance is returned.
    """
    try:
        aspect = (w / h) if w and h else 1.0
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        # A huge-int frame size (10**400 / 1) raised OverflowError
        # before normalized_distance could fall back to aspect 1.0.
        aspect = 1.0
    return gesture_pinch_distance(hand_landmarks_list, THUMB_TIP, INDEX_TIP, aspect)


# ----------------------------------------------------------------------
# HUD — designed panels, PIL typography with an OpenCV fallback
# ----------------------------------------------------------------------
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def _is_bold_font_candidate(path):
    # DejaVuSans-Bold.ttf / Arial Bold.ttf carry "bold" in the name;
    # arialbd.ttf (Windows) is the bold face with no "bold" substring.
    name = os.path.basename(path).lower()
    return "bold" in name or name.endswith("bd.ttf")


def _find_font_path(bold=False):
    """First existing candidate matching the requested weight.

    Falls back to any existing candidate, so a system with only one
    weight installed still gets a font instead of none.
    """
    preferred = [p for p in _FONT_CANDIDATES if _is_bold_font_candidate(p) == bold]
    for p in preferred + _FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


FONT_PATH = _find_font_path()
_FONT_CACHE = {}


def _font(size, bold=False):
    """
    Returns a font of `size`, in the requested weight. Prefers a real
    TTF (bold candidates when bold=True, regular ones otherwise);
    falls back to Pillow's scalable default font (ImageFont.load_default
    supports a size on Pillow >= 10.1), so the designed HUD still renders
    correctly on systems with no font files installed.
    """
    if not PIL_AVAILABLE:
        return None
    key = (size, bold)
    f = _FONT_CACHE.get(key)
    if f is None:
        try:
            # _find_font_path used to ignore `bold` entirely, and the
            # bold candidate is listed first, so every HUD font rendered
            # bold — including the FPS pill and hint panel that ask for
            # regular weight.
            path = _find_font_path(bold) or FONT_PATH
            f = ImageFont.truetype(path, size)
        except Exception:
            try:
                f = ImageFont.load_default(size)
            except TypeError:  # very old Pillow without size support
                f = ImageFont.load_default()
        _FONT_CACHE[key] = f
    return f


def _text_width(text, font):
    if not PIL_AVAILABLE or font is None:
        return int(8 * len(text))
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0]


def _pixel_offset(value):
    """Coerce a HUD offset/window dimension to an int, or None.

    blend_panel's alpha and panel contents already saturate bad
    values, but its x/y went straight to int(): a NaN offset (an
    animation progress gone wrong) raised ValueError, an infinite
    one OverflowError, and None a bare TypeError — each killing the
    render loop over a decorative HUD panel. _fill_window's window
    size had the same hole (a float size crashed the crop slice, a
    huge-int one overflowed the scale division). A value that is
    not a usable pixel coordinate is reported as None so callers
    can skip the decoration / leave the frame unfilled instead.
    """
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def blend_panel(frame, panel, x, y, alpha=1.0):
    """Alpha-composite a small RGBA numpy panel onto the BGR frame.
    `alpha` (0..1) scales the panel's opacity (used to fade the hint out)."""
    # An alpha above 1 wrapped uint8 arithmetic (alpha=2.0 turned a
    # 200-grey panel into 44) instead of saturating; clamp it first,
    # and fall back to fully opaque for a non-numeric value instead of
    # crashing on float() (see _clamped_number).
    alpha = _clamped_number(alpha, 1.0, 0.0, 1.0)
    if panel is None or alpha <= 0.0:
        return
    # Validate before unpacking the shape: a non-array panel (a plain
    # list is a natural caller mistake) used to crash on .shape with a
    # bare AttributeError instead of reaching the clear ValueError
    # below. Coerce first so the guard works on any input.
    panel = np.asarray(panel)
    # Panels are RGBA, but a plain RGB panel (no alpha channel) is a
    # natural caller mistake: slicing a [:, :, 3:4] alpha plane out of
    # it used to crash the broadcast below with a bare ValueError, so
    # treat it as fully opaque. Anything else is not a panel at all.
    if panel.ndim != 3 or panel.shape[2] not in (3, 4):
        raise ValueError("panel must be an RGB or RGBA image.")
    if panel.dtype.kind not in "biuf":
        # A string/object panel reached clip() below and died with a
        # bare UFuncTypeError, and a complex panel silently lost its
        # imaginary part with a ComplexWarning per frame — the same
        # hole the effects' _as_bgr already rejects. Fail with the
        # clear ValueError the shape guard above uses.
        raise ValueError("panel must contain numeric pixels.")
    # A non-uint8 panel (int16/float/list values above 255 or below 0)
    # wrapped in the final uint8 cast — 300 became 44 — and an alpha
    # plane of 510 extrapolated past opaque. Saturate the contents
    # like the alpha argument and the glow colors already do.
    # clip() alone leaves NaN untouched, so a NaN channel (or alpha)
    # still reached the uint8 cast below — undefined, plus a
    # RuntimeWarning per frame, and the panel composited black.
    # Saturate non-finite values like out-of-range ones, as the
    # effects already do for float pixels.
    panel = np.clip(
        np.nan_to_num(panel, nan=0.0, posinf=255.0, neginf=0.0), 0, 255
    )
    ph, pw = panel.shape[:2]
    x = _pixel_offset(x)
    y = _pixel_offset(y)
    if x is None or y is None:
        return
    x0 = max(x, 0)
    y0 = max(y, 0)
    x1 = min(x + pw, frame.shape[1])
    y1 = min(y + ph, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    sy0, sy1 = y0 - y, y1 - y
    sx0, sx1 = x0 - x, x1 - x
    if panel.shape[2] == 4:
        a = panel[sy0:sy1, sx0:sx1, 3:4].astype(np.float32) / 255.0
    else:
        a = np.ones((sy1 - sy0, sx1 - sx0, 1), dtype=np.float32)
    a *= float(alpha)
    rgb = panel[sy0:sy1, sx0:sx1, :3].astype(np.float32)
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (rgb * a + region * (1.0 - a)).astype(np.uint8)


def build_effect_panel(effect_idx, name, from_name, anim_p, accent):
    """
    Minimal HUD element: accent effect number + the effect name, with the
    slide/fade switch animation. That's all that's shown on screen — the
    pinch calibration data is deliberately not displayed.
    Returns an RGBA numpy array, or None if PIL is unavailable.
    """
    if not PIL_AVAILABLE:
        return None
    # A NaN/non-numeric animation progress crashed int() in the
    # crossfade below (and an over-run value slid the labels past
    # their endpoints); saturate it like the other render parameters,
    # falling back to the settled label (see _clamped_number).
    anim_p = _clamped_number(anim_p, 1.0, 0.0, 1.0)
    # The index and labels were the HUD inputs not yet saturated: a
    # string/float/None index crashed the f"{effect_idx + 1:02d}"
    # format below, and a non-string name/from_name crashed
    # _text_width — each killing the render loop over a decorative
    # panel. Fall back to the first effect / no label, like the
    # other bad HUD values fall back to their defaults.
    if (
        isinstance(effect_idx, bool)
        or not isinstance(effect_idx, (int, float))
        or (
            isinstance(effect_idx, float)
            and (not math.isfinite(effect_idx) or int(effect_idx) != effect_idx)
        )
    ):
        effect_idx = 0
    effect_idx = max(0, min(98, int(effect_idx)))
    if not isinstance(name, str):
        name = ""
    if not isinstance(from_name, str):
        from_name = None
    font_num = _font(13, bold=True)
    font_name = _font(28, bold=True)
    name_w = _text_width(name, font_name)
    from_w = _text_width(from_name, font_name) if from_name else 0
    W = max(300, 70 + max(name_w, from_w))
    H = 62
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((1, 1, W - 2, H - 2), radius=13,
                        fill=_pil_rgb(PANEL_FILL, 178), outline=_pil_rgb(PANEL_EDGE, 110), width=1)
    d.text((18, H // 2), f"{effect_idx + 1:02d}", font=font_num,
           fill=_pil_rgb(accent, 240), anchor="lm")
    y_name = H // 2
    if from_name is not None:
        fade = int(210 * (1.0 - anim_p))
        if fade > 2:
            d.text((52 - int(12 * anim_p), y_name), from_name,
                   font=font_name, fill=_pil_rgb(TEXT_HI, fade), anchor="lm")
        d.text((52 + int(12 * (1.0 - anim_p)), y_name), name,
               font=font_name, fill=_pil_rgb(TEXT_HI, int(255 * anim_p)), anchor="lm")
    else:
        d.text((52, y_name), name, font=font_name, fill=_pil_rgb(TEXT_HI, 255), anchor="lm")
    return np.array(img)


def build_fps_pill(fps):
    """Tiny unobtrusive FPS readout, top-right corner."""
    if not PIL_AVAILABLE:
        return None
    # A non-numeric fps crashed the format below, and NaN/inf/negative
    # values rendered as a nonsense readout ("nan FPS", "-5 FPS");
    # saturate it like the other render parameters (see
    # _clamped_number), so a bad reading shows 0 instead.
    fps = _clamped_number(fps, 0.0, 0.0, 999.0)
    txt = f"{fps:3.0f} FPS"
    font = _font(12, bold=True)
    W = _text_width(txt, font) + 28
    H = 24
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((1, 1, W - 2, H - 2), radius=12,
                        fill=_pil_rgb(PANEL_FILL, 135), outline=_pil_rgb(PANEL_EDGE, 75), width=1)
    d.text((14, H // 2), txt, font=font, fill=_pil_rgb(TEXT_LO, 235), anchor="lm")
    return np.array(img)


def build_hint_panel():
    """Short controls hint; fades out a few seconds after launch."""
    if not PIL_AVAILABLE:
        return None
    txt = "pinch: switch  |  1-8: jump  |  f: fullscreen  |  q: quit"
    font = _font(12)
    W = _text_width(txt, font) + 36
    H = 28
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((1, 1, W - 2, H - 2), radius=14,
                        fill=_pil_rgb(PANEL_FILL, 150), outline=_pil_rgb(PANEL_EDGE, 90), width=1)
    d.text((18, H // 2), txt, font=font, fill=_pil_rgb(TEXT_LO, 240), anchor="lm")
    return np.array(img)


def _hud_fallback(frame, effect_name, fps):
    """
    Minimal single-accent OpenCV HUD (only used if PIL is unavailable):
    effect name + tiny FPS, nothing else.
    """
    # Same bad-fps hole as build_fps_pill: a non-numeric value crashed
    # the format below and NaN rendered as "nan FPS".
    fps = _clamped_number(fps, 0.0, 0.0, 999.0)
    w = frame.shape[1]
    cv2.putText(frame, effect_name, (16, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, ACCENT, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.0f} FPS", (w - 118, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_LO, 1, cv2.LINE_AA)


def _fill_window(frame, win_w, win_h):
    """
    Resize `frame` to exactly fill the window (win_w x win_h) while keeping
    the frame's aspect ratio: uniform scale, then a symmetric center crop of
    whatever overflows. The image is NEVER stretched and no letterbox bars
    appear. On a matching-aspect display the crop is exactly zero, so a 16:9
    camera on a 16:9 monitor fills the screen 1:1.
    """
    fh, fw = frame.shape[:2]
    # The window rect comes from the OS, but a bad size must not kill
    # the loop: a float width crashed the crop slice below, a NaN or
    # string one crashed the comparison, and a huge-int one
    # overflowed the scale division (see _pixel_offset). Anything
    # that is not a plausible window dimension — non-numeric,
    # non-finite, or far beyond any real display (the CLI already
    # caps frames at 8K) — leaves the frame unfilled instead.
    win_w = _pixel_offset(win_w)
    win_h = _pixel_offset(win_h)
    if (
        win_w is None
        or win_h is None
        or not 0 < win_w <= 32768
        or not 0 < win_h <= 32768
        or fw <= 0
        or fh <= 0
    ):
        return frame
    if fw == win_w and fh == win_h:
        return frame
    scale = max(win_w / fw, win_h / fh)          # cover: fills both dimensions
    nw = int(math.ceil(fw * scale))
    nh = int(math.ceil(fh * scale))
    if nw != fw or nh != fh:
        scaled = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        scaled = frame
    x0 = (nw - win_w) // 2
    y0 = (nh - win_h) // 2
    return scaled[y0:y0 + win_h, x0:x0 + win_w]


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------
def main(argv=None):
    global CAM_INDEX, FRAME_W, FRAME_H, FULLSCREEN, DETECT_DOWNSCALE, VIGNETTE, MODEL_PATH
    args = parse_args(argv)
    CAM_INDEX, FRAME_W, FRAME_H = args.camera, args.width, args.height
    FULLSCREEN = not args.windowed
    DETECT_DOWNSCALE = args.downscale
    VIGNETTE = not args.no_vignette
    if args.model:
        MODEL_PATH = os.path.abspath(os.path.expanduser(args.model))
    try:
        ensure_model_downloaded()
    except RuntimeError as exc:
        print(f"Startup error: {exc}")
        return 1

    cap = cv2.VideoCapture(CAM_INDEX)

    if not cap.isOpened():
        print(f"Could not open webcam {CAM_INDEX}. Try --camera with another index.")
        return 1
    atexit.register(cap.release)

    # Ask for a 16:9 feed so the fullscreen fill is a 1:1 pixel map on 16:9
    # monitors (zero crop, zero stretch). Some backends ignore the request,
    # so read back what we actually got and fall back to other common 16:9
    # modes if the primary request didn't stick.
    for want_w, want_h in ((FRAME_W, FRAME_H), (1920, 1080), (960, 540), (640, 360)):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, want_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want_h)
        got_w = _capture_dimension(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        got_h = _capture_dimension(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if got_w > 0 and got_h > 0 and abs(got_w / got_h - want_w / want_h) < 0.02:
            break
    print(f"Camera feed: {got_w}x{got_h}")

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    try:
        landmarker = mp_vision.HandLandmarker.create_from_options(options)
    except Exception as exc:
        cap.release()
        print(f"Could not initialize MediaPipe: {exc}")
        return 1
    atexit.register(landmarker.close)
    atexit.register(cv2.destroyAllWindows)

    # ---- app state ---------------------------------------------------
    effect_idx = 0
    shot_count = 0
    # The hysteresis width comes from config (release - enter), not a
    # hardcoded 0.015: editing PINCH_RELEASE_THRESHOLD in config used to
    # silently do nothing because the release was always enter + 0.015.
    # At the defaults this is identical (0.055 + 0.015 = 0.070).
    try:
        pinch_width = config.PINCH_RELEASE_THRESHOLD - config.PINCH_ENTER_THRESHOLD
        pinch_trigger = PinchTrigger(args.pinch_threshold, min(0.22, args.pinch_threshold + pinch_width))
    except (TypeError, ValueError, OverflowError) as exc:
        # A hand-edited config.py can set PINCH_RELEASE_THRESHOLD at or
        # below PINCH_ENTER_THRESHOLD (or to a non-number): PinchTrigger
        # rejects that, but as a bare traceback it hides which setting is
        # wrong, so report it like the model startup error above.
        print(f"Startup error: invalid pinch thresholds in handportal/config.py: {exc}")
        return 1
    quad_smoother = QuadSmoother(alpha=0.35)

    detect_downscale = DETECT_DOWNSCALE
    vignette_enabled = VIGNETTE

    # transition state
    crossfade_prev_idx = None   # effect being faded out of
    crossfade_start = 0.0
    label_from = None           # effect name sliding out
    label_anim_start = 0.0
    portal_alpha = 0.0          # 0 = portal hidden, 1 = fully visible
    last_quad = None            # last known quad, kept for fade-out
    particles = []

    # timing / fps
    t0 = time.perf_counter()
    last_time = t0
    last_timestamp_ms = -1   # last VIDEO-mode timestamp handed to MediaPipe
    fps_accum = 0.0
    fps_frames = 0
    fps = 30.0

    hint_panel = build_hint_panel() if PIL_AVAILABLE else None
    fps_pill = build_fps_pill(fps) if PIL_AVAILABLE else None
    # Built lazily in the loop at the camera's real frame size: precomputing
    # it here at the requested size wasted a full-size layer (up to ~1.6 GB
    # transient at 8K) that the loop immediately rebuilt and discarded.
    vignette_layer = None

    # A headless machine (or an OpenCV build without a GUI backend)
    # raises cv2.error here; like every other startup failure, report
    # it plainly and exit 1 instead of dying with a bare traceback.
    try:
        cv2.namedWindow("Hand Portal", cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
        cv2.resizeWindow("Hand Portal", FRAME_W, FRAME_H)
    except cv2.error as exc:
        print(f"Could not open a display window: {exc} HandPortal needs a desktop session with a display.")
        return 1

    screen_res = _detect_screen_resolution()   # fallback for getWindowImageRect
    if screen_res:
        print(f"Detected screen: {screen_res[0]}x{screen_res[1]}")

    fullscreen = FULLSCREEN
    window_target = None     # (w, h) the video is scaled to, to fill the window
    window_check_t = 0.0     # when the window rect was last queried
    aspect_noted = False     # one-time notice if camera/screen aspects differ
    if fullscreen:
        try:
            cv2.waitKey(1)  # let the window initialize before going fullscreen
            cv2.setWindowProperty("Hand Portal", cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
            # Seed window_target immediately so the very first frame is filled
            if screen_res:
                window_target = screen_res
        except Exception:
            fullscreen = False

    print("Controls: 'q' quit | 's' screenshot | '1-8' jump to effect | '+/-' pinch sensitivity "
          "| 'f' fullscreen | 'd' downscaled detection | 'v' vignette "
          "| pinch (thumb+index, either hand) to switch effect")

    # A camera that stops mid-run is a failure, not a clean quit: the
    # camera-open failure above already returns 1, so this does too
    # instead of exiting 0 as if the user had pressed 'q'. A hand
    # detection failure is the same kind of failure, so it shares the
    # exit code.
    camera_failed = False
    detection_failed = False
    while True:
        ok, frame = cap.read()
        frame = _as_bgr_frame(frame) if ok else None
        if frame is None:
            print("Camera stopped returning frames; closing HandPortal.")
            camera_failed = True
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        now = time.perf_counter()
        raw_dt = now - last_time
        # dt is capped for animation stability; the FPS meter below
        # must use raw_dt, or the cap leaks into it and the HUD never
        # reports below 10 FPS however slow the machine really is.
        dt = min(raw_dt, 0.1)
        last_time = now
        t = now - t0

        def do_switch(new_idx, now=now):
            nonlocal effect_idx, crossfade_prev_idx, crossfade_start, label_from, label_anim_start
            if new_idx == effect_idx:
                return
            crossfade_prev_idx = effect_idx
            crossfade_start = now
            label_from = EFFECT_NAMES[effect_idx]
            label_anim_start = now
            effect_idx = new_idx

        # ---- hand detection (optionally downscaled; normalized landmark
        #      coords are scale-independent, so the full-res math is unchanged)
        scale = 0.5 if detect_downscale else 1.0
        if scale < 1.0:
            rgb = cv2.cvtColor(cv2.resize(frame, (int(w * scale), int(h * scale)),
                                          interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # VIDEO mode wants a monotonically increasing timestamp in ms.
        # Truncating to whole ms repeats the previous value whenever
        # two frames land inside the same millisecond (a fast machine,
        # downscaled detection, a small camera mode), and MediaPipe
        # rejects a non-increasing timestamp — which the handler below
        # turns into a fatal "Hand detection failed" exit. Step past
        # the last value handed out instead of dying for a fast frame.
        timestamp_ms = max(int((now - t0) * 1000), last_timestamp_ms + 1)
        last_timestamp_ms = timestamp_ms
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as exc:
            # A detection failure (a repeated timestamp, a model error)
            # used to kill the app with a bare traceback; report it
            # like the camera failures and exit 1 instead. Building
            # the MediaPipe image is part of the same step: a missing
            # native library (e.g. libGLESv2) raises here, not in
            # detect_for_video, and must fail the same clean way.
            print(f"Hand detection failed: {exc}; closing HandPortal.")
            detection_failed = True
            break

        # ---- pinch + box (independent systems, as required) -----------
        pinch_distances = []
        quad_pts = None

        hands_list = result.hand_landmarks  # list of list-of-21-landmarks

        if len(hands_list) == 2:
            hand_a, hand_b = hands_list
            raw_quad = build_quad_from_index_fingers(hand_a, hand_b, w, h)
            if raw_quad is None:
                # A glitchy landmark made this frame's quad unusable;
                # drop the frame like a one-hand frame instead of
                # crashing in the render or poisoning the smoother.
                quad_smoother.reset()
            else:
                quad_pts = quad_smoother.update(raw_quad)

            for hand in (hand_a, hand_b):
                d = pinch_distance(hand, w, h)
                pinch_distances.append(d)

        elif len(hands_list) == 1:
            # Still check single-hand pinch even if portal isn't formed
            quad_smoother.reset()
            for hand in hands_list:
                d = pinch_distance(hand, w, h)
                pinch_distances.append(d)

        else:
            quad_smoother.reset()

        # Edge-triggered switch: fire exactly once when pinch is first detected,
        # then require release (distance back above threshold) before it can
        # fire again. (No time-based cooldown — armed/disarmed state machine.)
        if pinch_trigger.update(pinch_distances):
            do_switch((effect_idx + 1) % len(EFFECTS))

        # ---- crossfade + label animation progress ---------------------
        if crossfade_prev_idx is not None:
            cross_p = min(1.0, (now - crossfade_start) / CROSSFADE_S)
            if cross_p >= 1.0:
                crossfade_prev_idx = None
        else:
            cross_p = 1.0

        if label_from is not None:
            label_p = min(1.0, (now - label_anim_start) / LABEL_ANIM_S)
            if label_p >= 1.0:
                label_from = None
        else:
            label_p = 1.0

        # ---- portal fade in / out + scale-in --------------------------
        target_alpha = 1.0 if quad_pts is not None else 0.0
        k = 1.0 - math.exp(-dt / PORTAL_FADE_S)
        portal_alpha += (target_alpha - portal_alpha) * k
        if quad_pts is not None:
            last_quad = quad_pts
        elif portal_alpha < 0.01:
            last_quad = None

        pulse = 0.5 + 0.5 * math.sin(t * 1.25)
        glow_color = _lerp_color(ACCENT, ACCENT_VIOLET, pulse)

        if last_quad is not None and portal_alpha > 0.005:
            quad = last_quad
            # gentle scale-in while the portal materializes (mask-only;
            # the effect pixels are never warped)
            grow = 0.92 + 0.08 * min(1.0, portal_alpha)
            if grow != 1.0:
                c = quad.mean(axis=0)
                quad = c + (quad - c) * grow

            prev_fn = EFFECTS[crossfade_prev_idx] if crossfade_prev_idx is not None else None
            render_portal_into_quad(frame, EFFECTS[effect_idx], quad,
                                    prev_effect_fn=prev_fn, blend=cross_p,
                                    alpha=portal_alpha)

            draw_portal_glow(frame, quad, glow_color,
                             (0.5 + 0.28 * math.sin(t * 2.1)) * portal_alpha)
            draw_corner_accents(frame, quad, glow_color, t, alpha=portal_alpha)

            if portal_alpha > 0.4:
                spawn_particles(particles, quad, 2 if random.random() < 0.7 else 1)

        particles = update_particles(particles, dt)
        draw_particles(frame, particles, glow_color)

        # ---- vignette --------------------------------------------------
        if vignette_enabled:
            if vignette_layer is None or vignette_layer.shape[:2] != (h, w):
                vignette_layer = make_vignette_layer(w, h)
            frame = cv2.multiply(frame, vignette_layer, scale=1.0 / 255.0)

        # ---- FPS -------------------------------------------------------
        fps_accum += raw_dt
        fps_frames += 1
        if fps_accum >= 0.25:
            fps = fps_frames / fps_accum
            fps_frames = 0
            fps_accum = 0.0
            if PIL_AVAILABLE:
                fps_pill = build_fps_pill(fps)

        # ---- fill the window edge-to-edge (aspect-preserving, no bars) -----
        if now - window_check_t > 0.5:
            window_check_t = now
            try:
                rect = cv2.getWindowImageRect("Hand Portal")
            except Exception:
                rect = None
            if rect is not None and len(rect) == 4 and rect[2] > 0 and rect[3] > 0:
                window_target = (rect[2], rect[3])
            elif fullscreen and screen_res:
                # getWindowImageRect failed — use detected screen resolution
                window_target = screen_res
            if window_target is not None and not aspect_noted:
                f_aspect = w / max(h, 1)
                w_aspect = window_target[0] / max(window_target[1], 1)
                if abs(f_aspect - w_aspect) > 0.03:
                    print("Note: camera aspect != screen aspect; the image is filled "
                          "with a symmetric edge-crop (no stretching, no bars). "
                          "A 16:9 camera/mode gives a perfect fill.")
                    aspect_noted = True
        if window_target is not None:
            frame = _fill_window(frame, window_target[0], window_target[1])

        # ---- HUD drawn AFTER the window fill, at display coordinates -------
        # (so the label/FPS/hint are never cropped by the center-crop, and stay
        # crisp instead of being upscaled with the video)
        dw, dh = frame.shape[1], frame.shape[0]
        if PIL_AVAILABLE:
            effect_panel = build_effect_panel(effect_idx, EFFECT_NAMES[effect_idx],
                                              label_from, label_p, glow_color)
            blend_panel(frame, effect_panel, 16, 16)
            if fps_pill is not None:
                blend_panel(frame, fps_pill, dw - fps_pill.shape[1] - 16, 16)
            # controls hint fades away a few seconds after launch
            hint_alpha = 1.0 - max(0.0, (t - HINT_SHOW_S) / HINT_FADE_S)
            if hint_panel is not None and hint_alpha > 0.02:
                blend_panel(frame, hint_panel, (dw - hint_panel.shape[1]) // 2,
                            dh - hint_panel.shape[0] - 14, alpha=hint_alpha)
        else:
            _hud_fallback(frame, EFFECT_NAMES[effect_idx], fps)

        cv2.imshow("Hand Portal", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            shot_count += 1
            fname = f"portal_shot_{time.strftime('%Y%m%d-%H%M%S')}-{shot_count}.png"
            # shot_count resets to 0 on every launch, so two runs taking
            # their first screenshot within the same second would
            # silently overwrite each other's file; bump until free.
            while os.path.exists(fname):
                shot_count += 1
                fname = f"portal_shot_{time.strftime('%Y%m%d-%H%M%S')}-{shot_count}.png"
            if cv2.imwrite(fname, frame):
                print(f"Saved {fname}")
            else:
                print(f"Could not save screenshot to {os.path.abspath(fname)}")
        elif key in (ord('+'), ord('=')):
            pinch_trigger.adjust(0.005)
            print(f"Pinch thresholds: {pinch_trigger.enter_threshold:.3f}/{pinch_trigger.release_threshold:.3f}")
        elif key == ord('-'):
            pinch_trigger.adjust(-0.005)
            print(f"Pinch thresholds: {pinch_trigger.enter_threshold:.3f}/{pinch_trigger.release_threshold:.3f}")
        elif key == ord('r'):
            pinch_trigger.reset()
            print(f"Pinch thresholds reset: {pinch_trigger.enter_threshold:.3f}/{pinch_trigger.release_threshold:.3f}")
        elif ord('1') <= key <= ord('9'):
            n = key - ord('1')
            if n < len(EFFECTS):
                do_switch(n)
                print(f"Effect: {EFFECT_NAMES[effect_idx]}")
        elif key == ord('d'):
            detect_downscale = not detect_downscale
            print(f"Downscaled detection: {'ON' if detect_downscale else 'OFF'}")
        elif key == ord('v'):
            vignette_enabled = not vignette_enabled
            print(f"Vignette: {'ON' if vignette_enabled else 'OFF'}")
        elif key == ord('f'):
            # Flip the flag only once the window actually changed mode:
            # the flag used to flip first, so a failed setWindowProperty
            # (a backend without fullscreen support) left the app
            # believing it was fullscreen — and printing "Fullscreen: ON"
            # — while the window stayed windowed. The startup fullscreen
            # attempt already resets the flag on failure; do the same
            # here, so the printed state always matches the window.
            try:
                if not fullscreen:
                    cv2.setWindowProperty("Hand Portal", cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN)
                    if screen_res:
                        window_target = screen_res
                else:
                    cv2.setWindowProperty("Hand Portal", cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_NORMAL)
                    cv2.resizeWindow("Hand Portal", FRAME_W, FRAME_H)
                    window_target = None
            except Exception:
                pass
            else:
                fullscreen = not fullscreen
            window_check_t = 0.0   # re-measure the window size immediately
            print(f"Fullscreen: {'ON' if fullscreen else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    return 1 if camera_failed or detection_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
