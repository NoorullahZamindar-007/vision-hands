"""Tests for the portal compositing path — the code that produces the
app's entire visual output.

These functions had zero coverage: effects, gestures, CLI, model
download and fonts were all tested, but the crop -> effect -> feathered
mask -> glow -> brackets -> particles composition was only exercised by
running the webcam app, so a compositing regression shipped silently.
All tests below are webcam-independent (synthetic frames only).
"""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import portal_app


def _quad(x0=50, y0=50, x1=150, y1=150):
    return np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32
    )


def _solid(value):
    return lambda crop: np.full_like(crop, value)


def test_render_portal_changes_inside_quad_only():
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    before = frame.copy()
    portal_app.render_portal_into_quad(frame, _solid(200), _quad())

    # Well inside the quad the effect lands (mask is 255 there).
    assert np.all(frame[100, 100] == 200)
    # Far outside the quad — beyond the feather band — nothing changes.
    assert np.array_equal(frame[5, 5], before[5, 5])
    assert np.array_equal(frame[195, 195], before[195, 195])
    assert np.array_equal(frame[5, 195], before[5, 195])


def test_render_portal_alpha_zero_leaves_frame_unchanged():
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    before = frame.copy()
    portal_app.render_portal_into_quad(frame, _solid(200), _quad(), alpha=0.0)

    assert np.array_equal(frame, before)


def test_render_portal_crossfade_blend_endpoints():
    # blend=0 must show the previous effect, blend=1 the new one;
    # the centre pixel is far from the feathered edge so the mask is 255.
    for blend, expected in ((0.0, 50), (1.0, 200)):
        frame = np.full((200, 200, 3), 100, dtype=np.uint8)
        portal_app.render_portal_into_quad(
            frame, _solid(200), _quad(), prev_effect_fn=_solid(50), blend=blend
        )
        assert np.all(frame[100, 100] == expected)


def test_render_portal_crossfade_blend_clamped():
    # blend is a 0..1 weight: above 1 it overshot the new effect to
    # white (255) and below 0 it undershot the old one to black,
    # because addWeighted saturates instead of erroring.
    for blend, expected in ((1.5, 200), (-0.5, 50)):
        frame = np.full((200, 200, 3), 100, dtype=np.uint8)
        portal_app.render_portal_into_quad(
            frame, _solid(200), _quad(), prev_effect_fn=_solid(50), blend=blend
        )
        assert np.all(frame[100, 100] == expected)


def _fake_hand(tip_x, tip_y):
    landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    landmarks[portal_app.INDEX_TIP] = SimpleNamespace(x=tip_x, y=tip_y)
    return landmarks


def test_build_quad_orders_corners_tl_tr_br_bl():
    quad = portal_app.build_quad_from_index_fingers(
        _fake_hand(0.2, 0.3), _fake_hand(0.6, 0.7), 200, 100
    )

    # Tips at (40, 30) and (120, 70) on a 200x100 frame.
    expected = np.array(
        [[40, 30], [120, 30], [120, 70], [40, 70]], dtype=np.float32
    )
    assert np.allclose(quad, expected)


def test_build_quad_enforces_minimum_box():
    # Both fingertips at the same spot: the box must not collapse to a
    # sliver — it is floored to a 20 px box centred on the point.
    quad = portal_app.build_quad_from_index_fingers(
        _fake_hand(0.5, 0.5), _fake_hand(0.5, 0.5), 200, 100
    )

    assert quad[0][0] == 90 and quad[1][0] == 110  # 20 px wide
    assert quad[0][1] == 40 and quad[2][1] == 60  # 20 px tall


def test_build_quad_returns_none_for_non_finite_landmark():
    # A glitchy landmark (NaN) used to make the quad NaN, and
    # math.floor(nan) in the render raised ValueError and killed the
    # app with a bare traceback. The frame is dropped instead.
    quad = portal_app.build_quad_from_index_fingers(
        _fake_hand(float("nan"), 0.3), _fake_hand(0.6, 0.7), 200, 100
    )

    assert quad is None


def test_build_quad_returns_none_for_infinite_landmark():
    quad = portal_app.build_quad_from_index_fingers(
        _fake_hand(0.2, 0.3), _fake_hand(float("inf"), 0.7), 200, 100
    )

    assert quad is None


def test_quad_smoother_ignores_non_finite_quad():
    # A NaN quad used to poison the EMA forever (0.35*x + 0.65*nan
    # == nan), so the portal never recovered even if the render were
    # guarded. The bad frame is dropped and the last good quad kept.
    smoother = portal_app.QuadSmoother(alpha=0.35)
    good = np.array([[40, 30], [120, 30], [120, 70], [40, 70]], dtype=np.float32)
    smoother.update(good)

    assert np.allclose(
        smoother.update(np.full((4, 2), np.nan, dtype=np.float32)), good
    )
    assert np.isfinite(smoother.smoothed).all()
    # A good frame afterwards still smooths from the good state.
    assert np.isfinite(smoother.update(good)).all()


def test_quad_smoother_non_finite_first_frame_returns_none():
    smoother = portal_app.QuadSmoother()

    assert smoother.update(np.full((4, 2), np.nan, dtype=np.float32)) is None


def test_quad_smoother_accepts_list_quads():
    # A quad passed as a plain list of points used to crash on the
    # second update: a list has no .shape, so the shape comparison
    # raised AttributeError and killed the render loop.
    smoother = portal_app.QuadSmoother(alpha=0.35)
    quad = [[40, 30], [120, 30], [120, 70], [40, 70]]

    first = smoother.update(quad)
    assert np.allclose(first, np.array(quad, dtype=np.float32))
    second = smoother.update(quad)
    assert np.allclose(second, np.array(quad, dtype=np.float32))
    assert isinstance(smoother.smoothed, np.ndarray)


def test_quad_smoother_drops_unparseable_quad():
    smoother = portal_app.QuadSmoother(alpha=0.35)
    good = np.array([[40, 30], [120, 30], [120, 70], [40, 70]], dtype=np.float32)
    smoother.update(good)

    assert np.allclose(smoother.update("not-a-quad"), good)
    assert np.isfinite(smoother.smoothed).all()


def test_quad_smoother_drops_wrong_shaped_quad():
    # A scalar, a 2-point list or a 3-D array parses as a finite float
    # array, so it used to be stored as the smoothed quad and returned
    # as if it were one — the shape check below only guarded the EMA
    # step. Drop it like a non-finite frame instead, keeping the last
    # good quad (or None when no good quad exists yet).
    assert portal_app.QuadSmoother().update(5.0) is None

    smoother = portal_app.QuadSmoother(alpha=0.35)
    good = np.array([[40, 30], [120, 30], [120, 70], [40, 70]], dtype=np.float32)
    smoother.update(good)

    assert np.allclose(smoother.update(5.0), good)
    assert np.allclose(smoother.update([[0, 0], [1, 1]]), good)
    assert np.allclose(smoother.update(np.zeros((2, 2, 2), dtype=np.float32)), good)
    assert np.allclose(smoother.smoothed, good)


def test_portal_glow_only_brightens():
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    before = frame.copy()
    portal_app.draw_portal_glow(frame, _quad(), (0, 0, 255), intensity=1.0)

    # Glow is additive: no pixel may get darker.
    assert np.all(frame.astype(np.int16) >= before.astype(np.int16))
    # And it actually does something near the edge.
    assert np.any(frame != before)


def test_corner_accents_draw_at_corners():
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_corner_accents(frame, _quad(), (0, 255, 0), t=0.0)

    # Brackets are drawn at the quad corners, not in the middle.
    assert np.any(frame[50:70, 50:70] != 100)
    assert np.array_equal(frame[100, 100], np.array([100, 100, 100], dtype=np.uint8))


def test_render_functions_accept_plain_list_quad():
    # A quad handed in as a plain list of points (from JSON, or a
    # caller building one by hand) used to crash render_portal_into_quad,
    # draw_portal_glow and draw_corner_accents on quad_pts[:, 0] with
    # TypeError — the same crash the QuadSmoother fix already covers
    # for the smoother. A list quad must render exactly like the array.
    quad_list = [[50, 50], [150, 50], [150, 150], [50, 150]]
    for fn, args in (
        (portal_app.render_portal_into_quad, (_solid(200), quad_list)),
        (portal_app.draw_portal_glow, (quad_list, (0, 0, 255))),
        (portal_app.draw_corner_accents, (quad_list, (0, 255, 0))),
    ):
        listed = np.full((200, 200, 3), 100, dtype=np.uint8)
        arrayed = np.full((200, 200, 3), 100, dtype=np.uint8)
        kwargs = {"intensity": 1.0} if fn is portal_app.draw_portal_glow else (
            {"t": 0.0} if fn is portal_app.draw_corner_accents else {}
        )
        fn(listed, *args, **kwargs)
        # Re-run the array form directly for a clean comparison.
        if fn is portal_app.render_portal_into_quad:
            fn(arrayed, _solid(200), _quad())
        elif fn is portal_app.draw_portal_glow:
            fn(arrayed, _quad(), (0, 0, 255), intensity=1.0)
        else:
            fn(arrayed, _quad(), (0, 255, 0), t=0.0)
        assert np.array_equal(listed, arrayed)
        assert np.any(listed != 100)


def test_render_functions_drop_malformed_quad():
    # A NaN point or a wrong-shaped quad must be dropped like a
    # non-finite frame, not raise in math.floor or the mask code.
    bad_quads = [
        [[50, 50], [150, 50], [150, 150], [50, float("nan")]],
        [[50, 50], [150, 50], [150, 150]],  # only 3 points
        "not-a-quad",
    ]
    for bad in bad_quads:
        frame = np.full((200, 200, 3), 100, dtype=np.uint8)
        before = frame.copy()
        portal_app.render_portal_into_quad(frame, _solid(200), bad)
        portal_app.draw_portal_glow(frame, bad, (0, 0, 255), intensity=1.0)
        portal_app.draw_corner_accents(frame, bad, (0, 255, 0), t=0.0)
        assert np.array_equal(frame, before)


def test_render_functions_tolerate_far_off_finite_quad():
    # A finite coordinate can still sit far outside int32 (1e30 from
    # a caller scaling landmarks wrong): draw_corner_accents handed
    # it to cv2.circle, which raised cv2.error and killed the render
    # loop, and the mask code's astype(np.int32) wrapped it to a
    # negative point with a RuntimeWarning. _as_quad saturates such
    # coordinates, so an entirely off-frame quad draws nothing and a
    # quad running off the right edge still fills to that edge.
    import warnings

    far = [[1e30, 1e30], [1e30, 1e30], [1e30, 1e30], [1e30, 1e30]]
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    before = frame.copy()
    portal_app.render_portal_into_quad(frame, _solid(200), far)
    portal_app.draw_portal_glow(frame, far, (0, 0, 255), intensity=1.0)
    portal_app.draw_corner_accents(frame, far, (0, 255, 0), t=0.0)
    assert np.array_equal(frame, before)

    overlapping = [[50, 50], [1e30, 50], [1e30, 150], [50, 150]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        portal_app.render_portal_into_quad(frame, _solid(200), overlapping)
        portal_app.draw_portal_glow(frame, overlapping, (0, 0, 255), intensity=1.0)
        portal_app.draw_corner_accents(frame, overlapping, (0, 255, 0), t=0.0)
    # The portal fills right up to the frame's right edge.
    assert np.all(frame[100, 190] >= 200)


def test_particles_spawn_drift_and_expire():
    particles = []
    portal_app.spawn_particles(particles, _quad(), 5)

    assert len(particles) == 5
    # All spawn at a quad corner.
    assert all(
        (p.x, p.y) in {(50.0, 50.0), (150.0, 50.0), (150.0, 150.0), (50.0, 150.0)}
        for p in particles
    )

    first = particles[0]
    x0, y0 = first.x, first.y
    alive = portal_app.update_particles(particles, dt=0.1)
    # A short step moves them but keeps them alive.
    assert len(alive) == 5
    assert (first.x, first.y) != (x0, y0)

    # A long step expires every particle (max life is 1.0 s).
    assert portal_app.update_particles(alive, dt=2.0) == []


def test_spawn_particles_drops_malformed_quad():
    # A malformed quad used to raise inside the render loop (a short
    # list hit IndexError on corners[3], None hit TypeError) even
    # though the portal itself was already dropped for that frame.
    for bad in (None, [(50.0, 50.0), (150.0, 50.0)], "not a quad"):
        particles = []
        portal_app.spawn_particles(particles, bad, 5)
        assert particles == []
    nan_quad = _quad()
    nan_quad[0, 0] = float("nan")
    particles = []
    portal_app.spawn_particles(particles, nan_quad, 5)
    assert particles == []


def test_spawn_particles_accepts_plain_list_quad():
    # A list of four points is a natural quad from JSON or a caller
    # building one by hand; it must spawn like the array form.
    particles = []
    portal_app.spawn_particles(particles, _quad().tolist(), 3)

    assert len(particles) == 3
    assert all(
        (p.x, p.y) in {(50.0, 50.0), (150.0, 50.0), (150.0, 150.0), (50.0, 150.0)}
        for p in particles
    )


def test_draw_particles_marks_the_frame():
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    particles = [portal_app.Particle(100.0, 100.0, 0.0, 0.0, 1.0, 0.4)]
    portal_app.draw_particles(frame, particles, (0, 255, 0))

    assert np.any(frame[95:106, 95:106] != 100)


def test_render_portal_negative_alpha_leaves_frame_unchanged():
    # A negative alpha wrapped uint8 (alpha=-0.5 rendered the portal
    # half-visible instead of hidden); it must behave exactly like 0.
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    before = frame.copy()
    portal_app.render_portal_into_quad(frame, _solid(200), _quad(), alpha=-0.5)

    assert np.array_equal(frame, before)


def test_render_portal_alpha_above_one_is_fully_opaque():
    # Above 1 the portal must stay fully opaque, never wrap back toward
    # transparent as the uint8 mask scaling used to do.
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.render_portal_into_quad(frame, _solid(200), _quad(), alpha=2.0)

    assert np.all(frame[100, 100] == 200)


def test_portal_glow_intensity_above_one_matches_full_intensity():
    # An intensity above 1 wrapped uint8 (1.004 -> 256 -> 0 made the
    # glow vanish, 1.5 came back dimmer than full); it must saturate.
    full = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_portal_glow(full, _quad(), (0, 0, 255), intensity=1.0)
    over = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_portal_glow(over, _quad(), (0, 0, 255), intensity=1.5)

    assert np.array_equal(over, full)


def test_portal_glow_negative_intensity_matches_zero():
    # A negative intensity must behave exactly like no glow at all.
    zero = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_portal_glow(zero, _quad(), (0, 0, 255), intensity=0.0)
    negative = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_portal_glow(negative, _quad(), (0, 0, 255), intensity=-0.5)

    assert np.array_equal(negative, zero)


def test_portal_glow_color_channels_saturate():
    # A channel above 255 wrapped uint8 on the np.array(color,
    # dtype=np.uint8) conversion (300 became 44, -5 became 251), so an
    # over-bright glow color silently rendered as the wrong color; it
    # must saturate per channel like intensity does.
    clamped = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_portal_glow(clamped, _quad(), (255, 0, 255), intensity=1.0)
    over = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_portal_glow(over, _quad(), (300, -5, 999), intensity=1.0)

    assert np.array_equal(over, clamped)
    assert np.any(over != 100)  # the saturated glow still draws


def test_portal_glow_non_color_falls_back_to_accent():
    # A value that is not a color at all must render with the default
    # accent instead of crashing on the uint8 conversion.
    for bad in ("not-a-color", None, (1, 2)):
        accent = np.full((200, 200, 3), 100, dtype=np.uint8)
        portal_app.draw_portal_glow(accent, _quad(), portal_app.ACCENT, intensity=1.0)
        fallback = np.full((200, 200, 3), 100, dtype=np.uint8)
        portal_app.draw_portal_glow(fallback, _quad(), bad, intensity=1.0)

        assert np.array_equal(fallback, accent)


def test_blend_panel_alpha_above_one_is_fully_opaque():
    # An alpha above 1 wrapped uint8 arithmetic (alpha=2.0 turned a
    # 200-grey panel into 44) instead of saturating at full opacity.
    panel = np.zeros((20, 20, 4), dtype=np.uint8)
    panel[:, :, :3] = 200
    panel[:, :, 3] = 255
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(frame, panel, 10, 10, alpha=2.0)

    assert np.all(frame[15, 15] == 200)


def test_blend_panel_rejects_non_array_panel():
    # A plain list panel is a natural caller mistake: the shape unpack
    # used to run before the panel-shape guard, so it crashed on
    # .shape with a bare AttributeError instead of the clear ValueError.
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)

    with pytest.raises(ValueError, match="panel must be an RGB or RGBA image"):
        portal_app.blend_panel(frame, [[1, 2, 3]], 0, 0)


def _opaque_panel(value=200):
    panel = np.zeros((20, 20, 4), dtype=np.uint8)
    panel[:, :, :3] = value
    panel[:, :, 3] = 255
    return panel


def test_blend_panel_clips_negative_offsets():
    # A panel hung off the top-left corner must composite its visible
    # part at the frame origin, not shift it or crash on the slice.
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(frame, _opaque_panel(), -10, -10, alpha=1.0)

    assert np.all(frame[0, 0] == 200)   # visible part lands at the origin
    assert np.all(frame[50, 50] == 100)  # far from the panel, untouched


def test_blend_panel_fully_outside_frame_leaves_frame_unchanged():
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    before = frame.copy()
    portal_app.blend_panel(frame, _opaque_panel(), 500, 500, alpha=1.0)

    assert np.array_equal(frame, before)


def test_hud_panels_return_rgba_arrays():
    # The PIL HUD builders had no coverage: a wrong height, a missing
    # alpha channel, or an empty panel would only show up on a live run.
    if not portal_app.PIL_AVAILABLE:
        pytest.skip("PIL is unavailable")

    effect = portal_app.build_effect_panel(0, "Thermal", None, 1.0, (255, 170, 64))
    assert effect.shape[0] == 62 and effect.shape[1] >= 300 and effect.shape[2] == 4
    assert effect.dtype == np.uint8
    assert np.any(effect[:, :, 3] > 0)  # the panel is not fully transparent

    fps = portal_app.build_fps_pill(59.4)
    assert fps.shape[0] == 24 and fps.shape[2] == 4 and fps.dtype == np.uint8
    assert np.any(fps[:, :, 3] > 0)

    hint = portal_app.build_hint_panel()
    assert hint.shape[0] == 28 and hint.shape[2] == 4 and hint.dtype == np.uint8
    assert np.any(hint[:, :, 3] > 0)


def test_effect_panel_accent_channels_saturate():
    # The same over-range color reached the HUD through _pil_rgb: an
    # accent above 255 raised ValueError from Pillow instead of
    # rendering at full strength, killing the render loop.
    if not portal_app.PIL_AVAILABLE:
        pytest.skip("PIL is unavailable")

    clamped = portal_app.build_effect_panel(0, "Thermal", None, 1.0, (255, 0, 255))
    over = portal_app.build_effect_panel(0, "Thermal", None, 1.0, (300, -5, 999))

    assert np.array_equal(over, clamped)
    # Infinite channels saturated like 999 instead of raising
    # OverflowError from int(round(inf)) in the render loop.
    infinite = portal_app.build_effect_panel(
        0, "Thermal", None, 1.0, (float("inf"), float("-inf"), 999)
    )
    assert np.array_equal(infinite, clamped)
    assert portal_app._clamped_color((float("inf"), float("-inf"), 999)) == (255, 0, 255)


def test_pil_rgb_alpha_saturates():
    # The channels were already saturated by _clamped_color, but the
    # alpha reached Pillow as-is: 300 (or -5 from an over-run
    # animation) is an invalid RGBA tuple, and a non-numeric alpha
    # crashed int() with a bare TypeError.
    assert portal_app._pil_rgb((255, 170, 64), 300)[3] == 255
    assert portal_app._pil_rgb((255, 170, 64), -5)[3] == 0
    assert portal_app._pil_rgb((255, 170, 64), None)[3] == 255
    assert portal_app._pil_rgb((255, 170, 64), "128")[3] == 128
    assert portal_app._pil_rgb((255, 170, 64))[3] == 255


def test_hud_builders_tolerate_bad_animation_and_fps_values():
    # A NaN animation progress crashed int() in the label crossfade,
    # a non-numeric fps crashed the pill's format, and NaN/negative
    # fps rendered as a nonsense readout. Saturate both like the
    # other render parameters instead of killing the render loop.
    if not portal_app.PIL_AVAILABLE:
        pytest.skip("PIL is unavailable")

    settled = portal_app.build_effect_panel(0, "Thermal", "Edge Mesh", 1.0, (255, 170, 64))
    for bad_anim in (float("nan"), None, "soon", 2.0):
        panel = portal_app.build_effect_panel(
            0, "Thermal", "Edge Mesh", bad_anim, (255, 170, 64)
        )
        assert np.array_equal(panel, settled)

    zero = portal_app.build_fps_pill(0)
    for bad_fps in (float("nan"), None, "fast", -5):
        assert np.array_equal(portal_app.build_fps_pill(bad_fps), zero)
    assert np.array_equal(
        portal_app.build_fps_pill(float("inf")), portal_app.build_fps_pill(999)
    )


def test_hud_fallback_draws_without_pil():
    # The OpenCV fallback HUD is only used when PIL is missing; it must
    # still draw the effect name and FPS instead of crashing.
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app._hud_fallback(frame, "Thermal", 30.0)

    assert np.any(frame[:40, :] != 100)  # text lands in the top strip

    # The fallback shares build_fps_pill's bad-fps hole: a non-numeric
    # value crashed its format and NaN drew "nan FPS".
    for bad_fps in (float("nan"), None, "fast", -5):
        frame = np.full((200, 200, 3), 100, dtype=np.uint8)
        portal_app._hud_fallback(frame, "Thermal", bad_fps)
        assert np.any(frame[:40, :] != 100)


def _no_display(monkeypatch):
    # Force every detection backend to fail: tkinter cannot be imported
    # and both shell probes raise, so the hardcoded fallback is reached.
    monkeypatch.setitem(sys.modules, "tkinter", None)
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("no such tool"))
    )


def test_detect_screen_resolution_falls_back_to_1080p(monkeypatch):
    # With no display server and no xrandr/xdpyinfo, the app must still
    # start fullscreen at a sane size instead of crashing.
    _no_display(monkeypatch)
    assert portal_app._detect_screen_resolution() == (1920, 1080)


def test_detect_screen_resolution_parses_xrandr(monkeypatch):
    # The asterisk marks the current mode line; the resolution is the
    # first token on that line.
    monkeypatch.setitem(sys.modules, "tkinter", None)
    xrandr = (
        "Screen 0: minimum 8 x 8, current 1920 x 1080, maximum 32767 x 32767\n"
        "HDMI-1 connected primary 1920x1080+0+0\n"
        "   1920x1080     60.00*+  59.94\n"
        "   1280x720      60.00\n"
    )
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: xrandr.encode()
    )
    assert portal_app._detect_screen_resolution() == (1920, 1080)


def test_detect_screen_resolution_parses_xdpyinfo(monkeypatch):
    # When xrandr is missing but xdpyinfo works, the dimensions line is
    # the fallback source.
    monkeypatch.setitem(sys.modules, "tkinter", None)

    def _fake_check_output(cmd, *args, **kwargs):
        if cmd == ["xrandr"]:
            raise FileNotFoundError("no xrandr")
        return b"  dimensions:    2560x1440 pixels (677x381 millimeters)\n"

    monkeypatch.setattr(subprocess, "check_output", _fake_check_output)
    assert portal_app._detect_screen_resolution() == (2560, 1440)


def test_detect_screen_resolution_handles_interlaced_and_zero_modes(monkeypatch):
    # An interlaced xrandr mode is named "1920x1080i": int("1080i")
    # raised ValueError and aborted the whole probe, so a display
    # running an interlaced current mode fell through to the 1080p
    # guess even though xrandr knew the real size.
    monkeypatch.setitem(sys.modules, "tkinter", None)
    xrandr = "   1920x1080i     60.00*+\n   1280x720      60.00\n"
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: xrandr.encode()
    )
    assert portal_app._detect_screen_resolution() == (1920, 1080)

    # A "0x0" report was accepted (unlike the tkinter branch, which
    # rejects non-positive sizes): (0, 0) is truthy, so main() seeded
    # the fullscreen window target with a size that does not exist.
    # It must fall through to the next probe / the 1080p fallback.
    def _fake_check_output(cmd, *args, **kwargs):
        if cmd == ["xrandr"]:
            return b"   0x0     60.00*+\n"
        return b"  dimensions:    0x0 pixels\n"

    monkeypatch.setattr(subprocess, "check_output", _fake_check_output)
    assert portal_app._detect_screen_resolution() == (1920, 1080)


def test_build_quad_returns_none_for_short_or_malformed_hand():
    # A hand list shorter than INDEX_TIP (or a landmark without .x/.y)
    # used to raise IndexError/AttributeError in the render loop; the
    # frame is dropped like a non-finite landmark instead.
    short_hand = [SimpleNamespace(x=0.5, y=0.5) for _ in range(5)]
    assert (
        portal_app.build_quad_from_index_fingers(short_hand, _fake_hand(0.6, 0.7), 200, 100)
        is None
    )

    malformed_hand = _fake_hand(0.2, 0.3)
    malformed_hand[portal_app.INDEX_TIP] = SimpleNamespace(y=0.3)  # no .x
    assert (
        portal_app.build_quad_from_index_fingers(
            malformed_hand, _fake_hand(0.6, 0.7), 200, 100
        )
        is None
    )

    # A dict-style hand without int keys raises KeyError on hand[8]
    # instead of IndexError — drop the frame like the others.
    assert (
        portal_app.build_quad_from_index_fingers(
            {}, _fake_hand(0.6, 0.7), 200, 100
        )
        is None
    )


def test_update_particles_ignores_negative_dt():
    # A negative dt used to grow particle life and accelerate them
    # (drag > 1); time never runs backwards, so the step is a no-op.
    particles = [portal_app.Particle(100.0, 100.0, 10.0, 0.0, 0.5, 0.4)]

    alive = portal_app.update_particles(particles, dt=-0.1)

    assert len(alive) == 1
    assert alive[0].life == 0.5
    assert (alive[0].x, alive[0].y) == (100.0, 100.0)
    assert alive[0].vx == 10.0


def test_draw_particles_tolerates_zero_max_life():
    # A particle with max_life 0 used to raise ZeroDivisionError; it
    # has no life left to show, so it draws fully faded instead.
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    particles = [portal_app.Particle(100.0, 100.0, 0.0, 0.0, 0.0, 0.4)]

    portal_app.draw_particles(frame, particles, (0, 255, 0))


def test_blend_panel_rgb_panel_is_fully_opaque():
    # A plain RGB panel (no alpha channel) used to crash the broadcast
    # below with a bare ValueError; it composites as fully opaque now.
    panel = np.full((20, 20, 3), 200, dtype=np.uint8)
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(frame, panel, 10, 10, alpha=1.0)

    assert np.all(frame[15, 15] == 200)
    assert np.all(frame[50, 50] == 100)  # far from the panel, untouched


def test_blend_panel_rgb_panel_honours_alpha():
    # The RGB-as-opaque path must still scale with the alpha argument,
    # like an RGBA panel with a flat 255 alpha channel does.
    panel = np.full((20, 20, 3), 200, dtype=np.uint8)
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(frame, panel, 10, 10, alpha=0.5)

    assert np.all(frame[15, 15] == 150)


def test_blend_panel_rejects_non_rgb_panel():
    # A panel that is neither RGB nor RGBA (a grayscale array, for
    # example) is a caller bug, not a frame to drop: fail with a clear
    # error instead of an IndexError on the channel slice.
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    with pytest.raises(ValueError, match="RGB or RGBA"):
        portal_app.blend_panel(frame, np.zeros((20, 20), dtype=np.uint8), 10, 10)


def test_render_params_fall_back_to_defaults_for_non_numeric_values():
    # A non-numeric alpha/blend/intensity/strength/inner used to escape
    # max()/float() as a bare TypeError or ValueError and kill the render
    # loop; each now falls back to its default (fully visible / new
    # effect / default vignette) and renders exactly like that default.
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.render_portal_into_quad(
        frame, _solid(200), _quad(), prev_effect_fn=_solid(50),
        alpha="x", blend="y",
    )
    expected = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.render_portal_into_quad(
        expected, _solid(200), _quad(), prev_effect_fn=_solid(50),
        alpha=1.0, blend=1.0,
    )
    assert np.array_equal(frame, expected)

    # NaN is not a number either: it must fall back the same way, not
    # poison the composite (NaN used to flow into the uint8 math).
    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.render_portal_into_quad(
        frame, _solid(200), _quad(), alpha=float("nan"), blend=float("nan")
    )
    assert np.array_equal(frame, expected)

    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_portal_glow(frame, _quad(), (255, 170, 64), "x")
    expected = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_portal_glow(expected, _quad(), (255, 170, 64), 1.0)
    assert np.array_equal(frame, expected)

    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_corner_accents(frame, _quad(), (255, 170, 64), 0.0, alpha="x")
    expected = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.draw_corner_accents(expected, _quad(), (255, 170, 64), 0.0, alpha=1.0)
    assert np.array_equal(frame, expected)

    panel = np.full((20, 20, 4), 200, dtype=np.uint8)
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(frame, panel, 10, 10, alpha="x")
    expected = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(expected, panel, 10, 10, alpha=1.0)
    assert np.array_equal(frame, expected)

    assert np.array_equal(
        portal_app.make_vignette_layer(64, 48, strength="x", inner="y"),
        portal_app.make_vignette_layer(64, 48, strength=0.30, inner=0.45),
    )


def test_spawn_particles_never_exceeds_the_cap():
    # The cap was only checked before the loop, so spawning 10 with
    # 149 alive left 159 particles — MAX_PARTICLES did not bound the
    # per-frame draw cost it exists to bound.
    particles = [
        portal_app.Particle(0.0, 0.0, 0.0, 0.0, 1.0, 0.3)
        for _ in range(portal_app.MAX_PARTICLES - 1)
    ]
    portal_app.spawn_particles(particles, _quad(), 10)
    assert len(particles) == portal_app.MAX_PARTICLES


def test_blend_panel_saturates_out_of_range_panel_values():
    # Panel contents were the one place left wrapping uint8: an int16
    # panel [300, -5, 999] composited as [44, 251, 231], and an alpha
    # plane of 510 extrapolated instead of reading as fully opaque.
    panel = np.zeros((20, 20, 4), dtype=np.int16)
    panel[:, :, 0] = 300
    panel[:, :, 1] = -5
    panel[:, :, 2] = 999
    panel[:, :, 3] = 510
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(frame, panel, 10, 10, alpha=1.0)

    assert list(frame[15, 15]) == [255, 0, 255]


def test_blend_panel_saturates_non_finite_panel_values():
    # clip() leaves NaN untouched, so a float panel with a NaN channel
    # reached the final uint8 cast — undefined, a RuntimeWarning per
    # frame, and the panel composited black. Non-finite values now
    # saturate like out-of-range ones (NaN/-inf to 0, +inf to 255),
    # as the effects already do for float pixels; a NaN alpha plane
    # reads as fully transparent instead of poisoning the composite.
    panel = np.zeros((20, 20, 4), dtype=np.float64)
    panel[:, :, 0] = float("nan")
    panel[:, :, 1] = float("inf")
    panel[:, :, 2] = float("-inf")
    panel[:, :, 3] = float("inf")
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(frame, panel, 10, 10, alpha=1.0)

    assert list(frame[15, 15]) == [0, 255, 0]

    panel[:, :, 3] = float("nan")
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.blend_panel(frame, panel, 10, 10, alpha=1.0)

    assert list(frame[15, 15]) == [100, 100, 100]


def test_draw_corner_accents_tolerates_bad_time_length_and_color():
    # alpha was clamped, but t/length/color were not: t=nan crashed
    # int() in the bracket math, a string t/length crashed the
    # multiplication, and an infinite color channel crashed _dim —
    # each killing the render loop for one bad frame parameter.
    def render(**kwargs):
        frame = np.full((200, 200, 3), 100, dtype=np.uint8)
        portal_app.draw_corner_accents(frame, _quad(), **kwargs)
        return frame

    expected = render(color=(0, 255, 0), t=0.0)
    assert np.array_equal(render(color=(0, 255, 0), t=float("nan")), expected)
    assert np.array_equal(render(color=(0, 255, 0), t="x"), expected)
    assert np.array_equal(
        render(color=(0, 255, 0), t=0.0, length="x"), expected
    )
    assert np.array_equal(
        render(color=(0, float("inf"), 0), t=0.0), expected
    )


def test_particle_spawn_and_update_tolerate_bad_count_and_dt():
    # A float/string spawn count crashed range()/min(), and a string
    # dt crashed max() — one bad caller value killed the render loop
    # even though particles are pure decoration.
    particles = []
    portal_app.spawn_particles(particles, _quad(), 2.9)
    assert len(particles) == 2
    portal_app.spawn_particles(particles, _quad(), "x")
    portal_app.spawn_particles(particles, _quad(), float("nan"))
    assert len(particles) == 2

    particle = portal_app.Particle(10.0, 10.0, 5.0, 0.0, 1.0, 0.3)
    for bad_dt in ("x", None, float("inf")):
        alive = portal_app.update_particles([particle], dt=bad_dt)
        assert alive == [particle]
        assert (particle.x, particle.life) == (10.0, 1.0)


def test_blend_panel_rejects_non_numeric_panel():
    # A string panel died in clip() with a bare UFuncTypeError and a
    # complex panel silently discarded its imaginary part (with a
    # ComplexWarning per frame); both are the clear ValueError the
    # shape guard already raises, like the effects' _as_bgr.
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    for bad in (np.full((20, 20, 4), "x"), np.full((20, 20, 4), 1 + 2j)):
        with pytest.raises(ValueError, match="numeric pixels"):
            portal_app.blend_panel(frame, bad, 10, 10)
    assert np.all(frame == 100)


def test_lerp_color_saturates():
    # _lerp_color was the one color helper that did not saturate: t=2
    # extrapolated to (510, 510, 510) for cv2 to wrap, and a NaN t
    # crashed int(round(nan)) in the render loop.
    assert portal_app._lerp_color((0, 0, 0), (255, 255, 255), 0.5) == (128, 128, 128)
    assert portal_app._lerp_color((0, 0, 0), (255, 255, 255), 2) == (255, 255, 255)
    assert portal_app._lerp_color((0, 0, 0), (255, 255, 255), -1) == (0, 0, 0)
    assert portal_app._lerp_color((10, 20, 30), (255, 255, 255), float("nan")) == (10, 20, 30)
    assert portal_app._lerp_color((300, -5, 999), (0, 0, 0), 0) == (255, 0, 255)


def test_huge_int_values_do_not_raise_overflow_error():
    # float(10**400) raises OverflowError, which none of the portal
    # helpers' TypeError/ValueError guards caught — the gesture helpers
    # were fixed for this, but a huge-int alpha/color/dt/time/quad
    # still killed the render loop from the portal side.
    huge = 10**400
    assert portal_app._clamped_number(huge, 1.0, 0.0, 1.0) == 1.0
    assert portal_app._clamped_number(-huge, 1.0, 0.0, 1.0) == 0.0
    assert portal_app._clamped_color((huge, -huge, 12)) == (255, 0, 12)
    assert portal_app._lerp_color((huge, 0, 0), (0, 0, 0), 0) == (255, 0, 0)
    with pytest.raises(ValueError, match="alpha"):
        portal_app.QuadSmoother(alpha=huge)
    smoother = portal_app.QuadSmoother(alpha=0.35)
    assert smoother.update([(huge, 0)] * 4) is None
    assert portal_app._as_quad([(huge, 0)] * 4) is None
    hand = [SimpleNamespace(x=0.1, y=0.1)] * 21
    assert portal_app.build_quad_from_index_fingers(hand, hand, huge, 100) is None
    assert portal_app.pinch_distance(hand, w=huge, h=1) == pytest.approx(0.0)
    particle = portal_app.Particle(10.0, 10.0, 5.0, 0.0, 1.0, 0.3)
    assert portal_app.update_particles([particle], dt=huge) == [particle]
    assert (particle.x, particle.life) == (10.0, 1.0)
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    portal_app.draw_corner_accents(frame, _quad(), (0, 255, 0), t=huge)
    assert portal_app.make_vignette_layer(4, 4, strength=huge).shape == (4, 4, 3)


def test_blend_panel_and_fill_window_tolerate_bad_offsets_and_sizes():
    # blend_panel saturated its alpha and panel contents, but x/y went
    # straight to int(): a NaN offset raised ValueError, an infinite
    # one OverflowError, and None a bare TypeError, killing the render
    # loop over a decorative HUD panel. _fill_window had the same
    # hole: a float window width crashed the crop slice, a NaN/string
    # one the comparison, and a huge-int one the scale division.
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    panel = _opaque_panel()
    for bad in (float("nan"), float("inf"), float("-inf"), None, [10]):
        portal_app.blend_panel(frame, panel, bad, 10)
        portal_app.blend_panel(frame, panel, 10, bad)
    assert np.all(frame == 100)

    for bad_w, bad_h in [
        (float("nan"), 100),
        (100, float("inf")),
        (None, 100),
        ("wide", 100),
        (10**400, 100),
        (0, 100),
        (-5, 100),
    ]:
        assert portal_app._fill_window(frame, bad_w, bad_h) is frame
    # A float window size truncates to whole pixels instead of
    # crashing the crop slice.
    assert portal_app._fill_window(frame, 50.9, 50.9).shape == (50, 50, 3)


def test_render_portal_normalises_or_drops_bad_effect_output():
    # The built-in effects always return a same-size BGR uint8 image,
    # but a custom effect returning the wrong shape, None, or a BGRA
    # frame used to die inside the cv2 blend with a bare cv2.error,
    # and an int16 result wrapped uint8 (300 rendered as 44). A
    # malformed output now drops that frame's portal, a convertible
    # one (gray/BGRA/list/int16) renders saturated, and a malformed
    # previous effect only loses the crossfade.
    for bad in (
        lambda crop: None,
        lambda crop: np.zeros((2, 2, 3), dtype=np.uint8),
        lambda crop: np.full(crop.shape[:2] + (2,), 200, dtype=np.uint8),
        lambda crop: "not an image",
    ):
        frame = np.full((200, 200, 3), 100, dtype=np.uint8)
        portal_app.render_portal_into_quad(frame, bad, _quad())
        assert np.all(frame == 100)

    for convertible in (
        lambda crop: np.full(crop.shape[:2], 200, dtype=np.uint8),
        lambda crop: np.dstack(
            [np.full(crop.shape, 200, dtype=np.uint8),
             np.full(crop.shape[:2], 255, dtype=np.uint8)]
        ),
        lambda crop: np.full(crop.shape, 200, dtype=np.uint8).tolist(),
        lambda crop: np.full(crop.shape, 300, dtype=np.int16),
    ):
        frame = np.full((200, 200, 3), 100, dtype=np.uint8)
        portal_app.render_portal_into_quad(frame, convertible, _quad())
        assert frame[100, 100].max() >= 200

    frame = np.full((200, 200, 3), 100, dtype=np.uint8)
    portal_app.render_portal_into_quad(
        frame, _solid(200), _quad(),
        prev_effect_fn=lambda crop: None, blend=0.5,
    )
    assert np.all(frame[100, 100] == 200)


def test_malformed_particles_are_dropped_not_fatal():
    # A particle with a NaN life never expired (nan <= 0 is False), so
    # it drifted forever until its position overflowed and crashed
    # draw_particles; a non-finite/non-numeric centre or size crashed
    # int()/cv2.circle directly. Malformed particles are now dropped
    # on update and skipped/clamped on draw, like other decoration.
    good = portal_app.Particle(100.0, 100.0, 10.0, 0.0, 1.0, 0.4)
    bad = [
        portal_app.Particle(0.0, 0.0, 10.0, 0.0, float("nan"), 0.4),
        portal_app.Particle(float("inf"), 0.0, 0.0, 0.0, 1.0, 0.4),
        portal_app.Particle(0.0, 0.0, float("nan"), 0.0, 1.0, 0.4),
        portal_app.Particle("x", 0.0, 0.0, 0.0, 1.0, 0.4),
        portal_app.Particle(1.7e308, 0.0, 1e308, 0.0, 1.0, 0.4),
    ]
    assert portal_app.update_particles([good, *bad], dt=0.1) == [good]

    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    portal_app.draw_particles(
        frame,
        [
            portal_app.Particle(float("nan"), 10.0, 0.0, 0.0, 1.0, 0.4),
            portal_app.Particle(1e30, 10.0, 0.0, 0.0, 1.0, 0.4),
            portal_app.Particle(10.0, 10.0, 0.0, 0.0, float("nan"), float("nan")),
            good,
        ],
        (0, 255, 0),
    )
    assert frame[100, 101].max() > 0
    # A finite-but-huge size saturates instead of overflowing round().
    portal_app.draw_particles(
        np.zeros((20, 20, 3), dtype=np.uint8),
        [portal_app.Particle(10.0, 10.0, 0.0, 0.0, 1.0, 1e308)],
        (0, 255, 0),
    )


def test_particle_entries_missing_fields_are_dropped_not_fatal():
    # Malformed field *values* were already dropped/skipped, but an
    # entry missing the fields entirely (None, a dict, a partial
    # object) raised AttributeError on p.life/p.x before the value
    # check could run, killing the render loop over decoration.
    good = portal_app.Particle(100.0, 100.0, 10.0, 0.0, 1.0, 0.4)
    partial = SimpleNamespace(x=10.0, y=10.0)
    assert portal_app.update_particles([None, {}, partial, good], dt=0.1) == [good]

    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    portal_app.draw_particles(frame, [None, {}, partial, good], (0, 255, 0))
    assert frame[100, 101].max() > 0


def test_as_bgr_frame_normalises_non_uint8_frames():
    # _as_bgr_frame only handled uint8: a bool/int32 grayscale frame
    # crashed cvtColor with a bare cv2.error instead of reading as an
    # unusable frame, and a bool BGR frame passed through untouched
    # (rendering near-black downstream). It now delegates to the
    # effects normaliser, like the effect inputs already did.
    bool_gray = portal_app._as_bgr_frame(np.ones((4, 4), dtype=bool))
    assert bool_gray.shape == (4, 4, 3)
    assert bool_gray.dtype == np.uint8
    assert bool_gray[0, 0].tolist() == [255, 255, 255]

    bool_bgr = portal_app._as_bgr_frame(np.ones((4, 4, 3), dtype=bool))
    assert bool_bgr.dtype == np.uint8
    assert bool_bgr[0, 0].tolist() == [255, 255, 255]

    int_gray = portal_app._as_bgr_frame(np.full((4, 4), 100, dtype=np.int32))
    assert int_gray.shape == (4, 4, 3)
    assert int_gray[0, 0].tolist() == [100, 100, 100]

    # Truly unusable frames still read as None, not a crash.
    assert portal_app._as_bgr_frame(np.zeros((4, 4, 2), dtype=np.uint8)) is None
    assert portal_app._as_bgr_frame(np.array([["a"] * 3] * 2)) is None
    assert portal_app._as_bgr_frame(None) is None
    assert portal_app._as_bgr_frame(np.zeros((0, 0, 3), dtype=np.uint8)) is None


def test_effect_panel_tolerates_bad_index_and_labels():
    # A string/float/None index crashed the f"{effect_idx + 1:02d}"
    # format and a non-string name/from_name crashed _text_width,
    # killing the render loop over a decorative HUD panel.
    if not portal_app.PIL_AVAILABLE:
        pytest.skip("PIL is unavailable")

    settled = portal_app.build_effect_panel(0, "Thermal", None, 1.0, (255, 170, 64))
    for bad_idx in ("1", 1.5, None, True, float("inf"), float("nan"), -1):
        panel = portal_app.build_effect_panel(
            bad_idx, "Thermal", None, 1.0, (255, 170, 64)
        )
        assert np.array_equal(panel, settled)
    # Non-string labels render as no label instead of crashing.
    panel = portal_app.build_effect_panel(0, None, 123, 1.0, (255, 170, 64))
    assert panel.shape[0] == 62 and panel.shape[2] == 4
