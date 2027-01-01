"""Gesture primitives independent from MediaPipe's runtime."""

import math
import numbers
from dataclasses import dataclass


def normalized_distance(a, b, aspect=1.0):
    """Return the 2D Euclidean distance between landmark-like objects.

    Landmark x is normalized by frame width and y by frame height, so
    on a 16:9 camera the same physical finger gap measures ~1.78x
    larger vertically than horizontally and pinch sensitivity
    depended on hand orientation. Passing aspect=w/h rescales dy
    into width units, keeping the horizontal calibration (and the
    existing thresholds) while making the distance isotropic. A
    non-positive or non-finite aspect falls back to 1.0 (the old
    behaviour) instead of crashing the gesture loop.
    """
    try:
        aspect = float(aspect)
    except (TypeError, ValueError, OverflowError):
        # float(10**400) raises OverflowError, not ValueError: a huge
        # int aspect crashed here instead of falling back like the
        # non-positive/non-finite values below.
        aspect = 1.0
    if not math.isfinite(aspect) or aspect <= 0:
        aspect = 1.0
    return math.hypot(a.x - b.x, (a.y - b.y) / aspect)


def pinch_distance(hand, thumb_tip=4, index_tip=8, aspect=1.0):
    # A hand list shorter than the tip indexes (or a landmark without
    # .x/.y) used to raise IndexError/AttributeError and kill the
    # gesture loop; there is no pinch distance to report, so return
    # NaN — PinchTrigger already drops non-finite readings, so the
    # frame is skipped like a missing hand. A dict-style hand without
    # int keys raises KeyError the same way, so it is dropped too.
    # A negative tip index did not raise: Python wraps it, so
    # thumb_tip=-1 silently measured the last landmark (pinky tip)
    # instead of the thumb, and thumb_tip=True measured landmark 1.
    # A wrong-landmark distance can fire/suppress a pinch on a real
    # hand, so reject non-index tips as NaN like a malformed hand.
    if any(
        isinstance(tip, bool) or not isinstance(tip, numbers.Integral) or tip < 0
        for tip in (thumb_tip, index_tip)
    ):
        return float("nan")
    try:
        return normalized_distance(hand[thumb_tip], hand[index_tip], aspect)
    except (IndexError, AttributeError, TypeError, KeyError, OverflowError):
        # OverflowError: math.hypot on a huge-int coordinate
        # (10**400) raises it instead of returning inf, so one glitchy
        # landmark killed the gesture loop instead of being dropped.
        return float("nan")


def _is_finite_reading(value):
    # math.isfinite(10**400) raises OverflowError instead of
    # returning a bool: a huge-int reading (a caller passing raw
    # pixel counts scaled wrong, say) crashed PinchTrigger.update
    # instead of being dropped like a NaN/inf reading. Dropping it
    # is also the right outcome either way — a huge positive
    # distance is past the release threshold, so the empty set it
    # leaves behind re-arms a disarmed trigger exactly as a release
    # would, and a huge negative one must not fire a pinch.
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass
class PinchTrigger:
    """One-shot pinch detector with hysteresis to reject landmark jitter."""

    enter_threshold: float = 0.055
    release_threshold: float = 0.070
    armed: bool = True

    def __post_init__(self):
        # A non-numeric threshold used to raise a bare TypeError from
        # the comparison below ("'<' not supported between instances
        # of 'int' and 'str'") — the same hole QuadSmoother already
        # closes for its alpha, so coerce here and reject the same way.
        # A bool is not a threshold (True silently became enter=1.0),
        # and an infinite release passed 0 < enter < release while
        # making the hysteresis width infinite, so the trigger could
        # only ever re-arm on a missing hand. Reject both like the
        # non-finite delta adjust() already rejects.
        if isinstance(self.enter_threshold, bool) or isinstance(
            self.release_threshold, bool
        ):
            raise ValueError("pinch thresholds must be numbers satisfying 0 < enter < release")
        try:
            self.enter_threshold = float(self.enter_threshold)
            self.release_threshold = float(self.release_threshold)
        except (TypeError, ValueError, OverflowError) as exc:
            # OverflowError: float(10**400) — a huge-int threshold
            # escaped as a bare OverflowError, not this ValueError.
            raise ValueError("pinch thresholds must be numbers satisfying 0 < enter < release") from exc
        if not (
            math.isfinite(self.enter_threshold)
            and math.isfinite(self.release_threshold)
            and 0 < self.enter_threshold < self.release_threshold
        ):
            raise ValueError("pinch thresholds must be numbers satisfying 0 < enter < release")
        self._initial_enter = self.enter_threshold
        self._initial_release = self.release_threshold
        # Fixed at construction: adjust() used to recompute the width from
        # the current (possibly cap-clamped) thresholds, so a wide
        # hysteresis permanently narrowed every time the release cap bound.
        self._width = self.release_threshold - self.enter_threshold

    def update(self, distances):
        # A single reading (or None for "no hand") is a natural call:
        # without this the generator below raises TypeError on a
        # non-iterable instead of treating it as one reading (or none).
        # A bool is the same: the single-value branch below excludes
        # bools, so True used to fall through to the generator and
        # raise TypeError ("'bool' object is not iterable"), killing
        # the gesture loop. Treat it as no reading, like None.
        if distances is None or isinstance(distances, bool):
            distances = []
        # numbers.Real covers numpy scalars too: a single np.float32
        # reading used to fall through to the generator below and raise
        # TypeError ("numpy.float32 object is not iterable"), killing
        # the gesture loop, and np floats inside a list were silently
        # dropped by the (int, float) filter, so a pinch computed in
        # numpy never fired. Bools stay excluded (True is a Real).
        elif isinstance(distances, numbers.Real) and not isinstance(distances, bool):
            distances = [distances]
        # A non-finite reading (NaN/inf from a glitchy landmark) is not a
        # pinch, but it is also not a release: comparing against it is
        # False either way, so a disarmed trigger would never re-arm and
        # pinch-to-switch would die silently. Drop such readings, which
        # makes them behave like a missing hand (no pinch, and a disarmed
        # trigger re-arms on the empty set, as before). A non-numeric
        # reading (None, or a stray string from a caller passing raw
        # landmark data) used to raise TypeError inside math.isfinite
        # and kill the gesture loop; drop those the same way.
        values = tuple(
            d for d in distances
            if isinstance(d, numbers.Real) and not isinstance(d, bool) and _is_finite_reading(d)
        )
        if self.armed and any(d < self.enter_threshold for d in values):
            self.armed = False
            return True
        if not self.armed and (not values or all(d > self.release_threshold for d in values)):
            self.armed = True
        return False

    def adjust(self, delta):
        # A non-numeric delta used to raise a bare TypeError from the
        # addition below — same class as the threshold hole above.
        # A bool is not a delta either: adjust(True) added 1.0 and
        # slammed the threshold to its cap.
        if isinstance(delta, bool):
            raise ValueError("pinch adjust delta must be a number.")
        try:
            delta = float(delta)
        except (TypeError, ValueError, OverflowError) as exc:
            # OverflowError: float(10**400), same hole as above.
            raise ValueError("pinch adjust delta must be a number.") from exc
        # A non-finite delta passes float() but collapses the
        # thresholds: max(0.005, nan) is 0.005 (NaN comparisons are
        # False), so adjust(nan) silently made the pinch hyper-sensitive
        # instead of erroring like construction does.
        if not math.isfinite(delta):
            raise ValueError("pinch adjust delta must be a finite number.")
        self.enter_threshold = min(0.20, max(0.005, self.enter_threshold + delta))
        self.release_threshold = min(0.22, self.enter_threshold + self._width)

    def reset(self):
        """Restore the thresholds this trigger was constructed with."""
        self.enter_threshold = self._initial_enter
        self.release_threshold = self._initial_release
        self.armed = True
