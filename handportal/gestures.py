"""Gesture primitives independent from MediaPipe's runtime."""

import math
import numbers
from dataclasses import dataclass


def normalized_distance(a, b):
    """Return the 2D Euclidean distance between landmark-like objects."""
    return math.hypot(a.x - b.x, a.y - b.y)


def pinch_distance(hand, thumb_tip=4, index_tip=8):
    # A hand list shorter than the tip indexes (or a landmark without
    # .x/.y) used to raise IndexError/AttributeError and kill the
    # gesture loop; there is no pinch distance to report, so return
    # NaN — PinchTrigger already drops non-finite readings, so the
    # frame is skipped like a missing hand. A dict-style hand without
    # int keys raises KeyError the same way, so it is dropped too.
    try:
        return normalized_distance(hand[thumb_tip], hand[index_tip])
    except (IndexError, AttributeError, TypeError, KeyError):
        return float("nan")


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
        try:
            self.enter_threshold = float(self.enter_threshold)
            self.release_threshold = float(self.release_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("pinch thresholds must be numbers satisfying 0 < enter < release") from exc
        if not 0 < self.enter_threshold < self.release_threshold:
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
        if distances is None:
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
            if isinstance(d, numbers.Real) and not isinstance(d, bool) and math.isfinite(d)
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
        try:
            delta = float(delta)
        except (TypeError, ValueError) as exc:
            raise ValueError("pinch adjust delta must be a number.") from exc
        self.enter_threshold = min(0.20, max(0.005, self.enter_threshold + delta))
        self.release_threshold = min(0.22, self.enter_threshold + self._width)

    def reset(self):
        """Restore the thresholds this trigger was constructed with."""
        self.enter_threshold = self._initial_enter
        self.release_threshold = self._initial_release
        self.armed = True
