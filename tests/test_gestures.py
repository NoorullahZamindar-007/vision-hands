from types import SimpleNamespace

import pytest

from handportal.gestures import PinchTrigger, normalized_distance, pinch_distance


def point(x, y):
    return SimpleNamespace(x=x, y=y)


def test_normalized_distance():
    assert normalized_distance(point(0, 0), point(0.03, 0.04)) == pytest.approx(0.05)


def test_pinch_distance_uses_thumb_and_index():
    hand = [point(0, 0) for _ in range(21)]
    hand[4], hand[8] = point(0.1, 0.2), point(0.4, 0.6)
    assert pinch_distance(hand) == pytest.approx(0.5)


def test_pinch_distance_is_isotropic_with_frame_aspect():
    # On a 1280x720 frame, fingers 70px apart must measure the same
    # horizontally and vertically; without the aspect correction the
    # vertical gap measured ~1.78x larger, so a vertical pinch fired
    # with far less finger travel than a horizontal one.
    aspect = 1280 / 720
    horizontal = normalized_distance(point(0, 0), point(70 / 1280, 0), aspect)
    vertical = normalized_distance(point(0, 0), point(0, 70 / 720), aspect)
    assert horizontal == pytest.approx(vertical)
    assert horizontal == pytest.approx(70 / 1280)
    # Default aspect keeps the old per-axis behaviour, and a bogus
    # aspect falls back to it instead of crashing.
    assert normalized_distance(point(0, 0), point(0.03, 0.04)) == pytest.approx(0.05)
    assert normalized_distance(point(0, 0), point(0.03, 0.04), aspect=0) == pytest.approx(0.05)
    assert normalized_distance(point(0, 0), point(0.03, 0.04), aspect=float("nan")) == pytest.approx(0.05)


def test_trigger_fires_once_until_full_release():
    trigger = PinchTrigger(0.055, 0.070)
    assert trigger.update([0.05]) is True
    assert trigger.update([0.04]) is False
    assert trigger.update([0.06]) is False
    assert trigger.update([0.08]) is False
    assert trigger.update([0.05]) is True


def test_trigger_validates_thresholds():
    with pytest.raises(ValueError):
        PinchTrigger(0.08, 0.07)


def test_trigger_rejects_non_numeric_thresholds():
    # A non-numeric threshold used to raise a bare TypeError from the
    # comparison in __post_init__ — the same hole QuadSmoother already
    # closes for its alpha.
    for bad in (("a", "b"), (None, 0.07), (0.055, "x")):
        with pytest.raises(ValueError):
            PinchTrigger(*bad)


def test_adjust_rejects_non_numeric_delta():
    trigger = PinchTrigger(0.055, 0.070)

    # A non-numeric delta used to raise a bare TypeError from the
    # addition in adjust().
    with pytest.raises(ValueError):
        trigger.adjust("x")

    assert trigger.enter_threshold == pytest.approx(0.055)


def test_adjust_rejects_non_finite_delta():
    trigger = PinchTrigger(0.055, 0.070)

    # float("nan") passes float() but collapses the thresholds:
    # max(0.005, nan) is 0.005, so the pinch became hyper-sensitive
    # with no error. Same for inf.
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            trigger.adjust(bad)

    assert trigger.enter_threshold == pytest.approx(0.055)
    assert trigger.release_threshold == pytest.approx(0.070)


def test_adjust_keeps_hysteresis_width():
    trigger = PinchTrigger(0.055, 0.070)
    trigger.adjust(0.005)
    assert trigger.enter_threshold == pytest.approx(0.060)
    assert trigger.release_threshold == pytest.approx(0.075)

    trigger.adjust(-0.010)
    assert trigger.enter_threshold == pytest.approx(0.050)
    assert trigger.release_threshold == pytest.approx(0.065)


def test_adjust_does_not_ratchet_hysteresis_when_release_cap_binds():
    # With a wide hysteresis the release cap (0.22) binds on a big upward
    # adjust; adjust() used to recompute the width from the clamped
    # thresholds, so the width shrank (0.04 -> 0.02) and never recovered.
    trigger = PinchTrigger(0.18, 0.22)
    trigger.adjust(0.03)  # enter 0.20, release capped at 0.22
    assert trigger.enter_threshold == pytest.approx(0.20)
    assert trigger.release_threshold == pytest.approx(0.22)

    trigger.adjust(-0.03)  # enter 0.17: the width must still be 0.04
    assert trigger.enter_threshold == pytest.approx(0.17)
    assert trigger.release_threshold == pytest.approx(0.21)


def test_adjust_clamps_enter_threshold_bounds():
    trigger = PinchTrigger(0.055, 0.070)
    trigger.adjust(-1.0)
    assert trigger.enter_threshold == pytest.approx(0.005)
    assert trigger.release_threshold > trigger.enter_threshold

    trigger.adjust(1.0)
    assert trigger.enter_threshold == pytest.approx(0.20)
    assert trigger.release_threshold > trigger.enter_threshold


def test_adjusted_trigger_still_fires_and_releases():
    trigger = PinchTrigger(0.055, 0.070)
    trigger.adjust(0.010)  # enter 0.065, release 0.080
    assert trigger.update([0.060]) is True
    assert trigger.update([0.070]) is False  # between enter and release: no refire
    assert trigger.update([0.085]) is False  # released
    assert trigger.update([0.060]) is True


def test_reset_restores_initial_thresholds():
    trigger = PinchTrigger(0.055, 0.070)
    trigger.adjust(0.005)
    trigger.update([0.050])  # fire once so the trigger is disarmed
    assert trigger.armed is False

    trigger.reset()
    assert trigger.enter_threshold == pytest.approx(0.055)
    assert trigger.release_threshold == pytest.approx(0.070)
    assert trigger.armed is True


def test_non_finite_distances_do_not_break_trigger():
    # A NaN reading is neither a pinch nor (under raw comparisons) a
    # release: without filtering, a disarmed trigger stuck on NaN input
    # never re-armed and pinch-to-switch died silently.
    trigger = PinchTrigger(0.055, 0.070)
    assert trigger.update([0.050]) is True  # disarmed
    assert trigger.update([float("nan")]) is False  # no pinch, but re-arms
    assert trigger.armed is True
    assert trigger.update([float("nan")]) is False  # armed: NaN is not a pinch
    assert trigger.update([0.050]) is True


def test_non_numeric_distances_do_not_break_trigger():
    # A None or string reading used to raise TypeError inside
    # math.isfinite and kill the gesture loop; like NaN it is now
    # dropped, so a disarmed trigger re-arms and a real pinch still fires.
    trigger = PinchTrigger(0.055, 0.070)
    assert trigger.update([0.050]) is True  # disarmed
    assert trigger.update([None, "0.09"]) is False  # no pinch, but re-arms
    assert trigger.armed is True
    assert trigger.update([None]) is False  # armed: not a pinch
    assert trigger.update([0.050]) is True


def test_scalar_and_none_distances_do_not_break_trigger():
    # A bare number or None is not iterable, so update() used to raise
    # TypeError on the generator instead of treating it as one reading
    # (or no hand at all).
    trigger = PinchTrigger(0.055, 0.070)
    assert trigger.update(0.050) is True  # single reading: pinch
    assert trigger.update(0.04) is False  # still disarmed
    assert trigger.update(None) is False  # no hand: re-arms
    assert trigger.armed is True
    assert trigger.update(0.050) is True
    assert trigger.update(float("nan")) is False  # non-finite scalar: no pinch
    assert trigger.update("0.04") is False  # non-numeric scalar: no pinch


def test_bool_distances_do_not_break_trigger():
    # The single-value branch excludes bools, so True used to fall
    # through to the generator and raise TypeError ("'bool' object is
    # not iterable"), killing the gesture loop. A bool is no reading,
    # like None.
    trigger = PinchTrigger(0.055, 0.070)
    assert trigger.update(True) is False
    assert trigger.update(False) is False
    assert trigger.armed is True
    assert trigger.update(0.050) is True


def test_numpy_scalar_distances_fire_like_python_floats():
    # Landmark math in numpy hands back np.float32/np.float64: a single
    # np.float32 reading used to raise TypeError ("numpy.float32 object
    # is not iterable") and np floats inside a list were silently
    # dropped by the (int, float) filter, so a numpy-computed pinch
    # never fired. A bool stays excluded (True is a Real) and a NaN
    # numpy scalar behaves like a NaN float.
    pytest.importorskip("numpy")
    import numpy as np

    trigger = PinchTrigger(0.055, 0.070)
    assert trigger.update(np.float32(0.050)) is True  # single reading: pinch
    assert trigger.update(np.float64(0.04)) is False  # still disarmed
    assert trigger.update(np.float32(float("nan"))) is False  # no pinch, re-arms
    assert trigger.armed is True
    assert trigger.update([np.float32(0.050)]) is True  # list of numpy floats: pinch
    assert trigger.update([np.float64(0.080)]) is False  # released
    assert trigger.update([True]) is False  # bool is not a distance
    assert trigger.update([np.float32(0.050)]) is True


def test_pinch_distance_returns_nan_for_short_or_malformed_hand():
    # A hand list shorter than the tip indexes (or a landmark without
    # .x/.y) used to raise IndexError/AttributeError and kill the
    # gesture loop; there is no pinch distance to report, so it reads
    # as NaN, which PinchTrigger already drops like a missing hand.
    import math

    short_hand = [point(0, 0) for _ in range(5)]
    assert math.isnan(pinch_distance(short_hand))

    malformed_hand = [point(0, 0) for _ in range(21)]
    malformed_hand[4] = SimpleNamespace(y=0.2)  # no .x
    assert math.isnan(pinch_distance(malformed_hand))

    # A dict-style hand without int keys raises KeyError on hand[4]
    # instead of IndexError — drop it as NaN like the others.
    assert math.isnan(pinch_distance({}))
    assert math.isnan(pinch_distance({"thumb": point(0, 0)}))

    # And NaN readings never fire the trigger.
    trigger = PinchTrigger(0.055, 0.070)
    assert trigger.update([pinch_distance(short_hand)]) is False


def test_trigger_rejects_bool_and_infinite_thresholds():
    # True silently became enter=1.0, and an infinite release passed
    # 0 < enter < release with an infinite hysteresis width, so the
    # trigger could only re-arm on a missing hand.
    for bad in ((True, 2), (0.055, True), (0.055, float("inf"))):
        with pytest.raises(ValueError):
            PinchTrigger(*bad)

    # adjust(True) added 1.0 and slammed the threshold to its cap.
    trigger = PinchTrigger(0.055, 0.070)
    with pytest.raises(ValueError):
        trigger.adjust(True)
    assert trigger.enter_threshold == pytest.approx(0.055)


def test_huge_int_values_do_not_raise_overflow_error():
    # float(10**400) / math.hypot(10**400) raise OverflowError, which
    # none of the TypeError/ValueError guards caught: a huge-int aspect,
    # landmark coordinate, threshold or delta crashed the gesture loop
    # instead of falling back / being dropped / raising ValueError.
    import math as _math

    assert normalized_distance(point(0, 0), point(0.03, 0.04), aspect=10**400) == pytest.approx(0.05)
    hand = [point(0, 0) for _ in range(21)]
    hand[8] = point(10**400, 0)
    assert _math.isnan(pinch_distance(hand))
    with pytest.raises(ValueError):
        PinchTrigger(10**400, 10**401)
    with pytest.raises(ValueError):
        PinchTrigger().adjust(10**400)

    # A huge-int *reading* crashed update() the same way:
    # math.isfinite(10**400) raises OverflowError in the filter, so
    # one bad reading killed the gesture loop instead of being
    # dropped like a NaN. A huge positive distance is past the
    # release threshold, so dropping it re-arms a disarmed trigger
    # exactly as a release would; a huge negative one must not fire.
    trigger = PinchTrigger(0.055, 0.070)
    assert trigger.update([10**400]) is False
    assert trigger.update(10**400) is False
    assert trigger.armed is True
    assert trigger.update([0.01, 10**400]) is True  # a real pinch still fires
    assert trigger.update([10**400]) is False
    assert trigger.armed is True  # ...and the huge reading re-armed it
    assert trigger.update([-10**400]) is False


def test_pinch_distance_rejects_negative_and_bool_tip_indexes():
    # A negative tip index wraps in Python, so thumb_tip=-1 silently
    # measured the last landmark (pinky tip) and thumb_tip=True
    # measured landmark 1 — a wrong-landmark distance that could
    # fire/suppress a pinch instead of reading as no pinch (NaN).
    import math

    hand = [point(i / 100, 0) for i in range(21)]
    assert math.isnan(pinch_distance(hand, thumb_tip=-1, index_tip=8))
    assert math.isnan(pinch_distance(hand, thumb_tip=4, index_tip=-13))
    assert math.isnan(pinch_distance(hand, thumb_tip=True, index_tip=8))
    assert math.isnan(pinch_distance(hand, thumb_tip=4.0, index_tip=8))
    # The real tips still measure normally.
    assert pinch_distance(hand) == pytest.approx(0.04)
