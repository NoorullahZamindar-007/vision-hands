import numpy as np
import pytest

import portal_app


def test_effects_preserve_shape_and_dtype():
    image = np.full((80, 120, 3), 127, dtype=np.uint8)
    for effect in portal_app.EFFECTS:
        result = effect(image)
        assert result.shape == image.shape
        assert result.dtype == np.uint8


def test_effects_handle_realistic_noise_image():
    # The flat-gray image in test_effects_preserve_shape_and_dtype never
    # exercises the real paths: edge_mesh finds zero edges,
    # grayscale_sketch's cv2.divide never sees a near-zero denominator,
    # pixel_mosaic's seam lines are invisible, and np.roll wrap-around in
    # invert_glitch/chromatic is undetectable. Noise exercises all of them.
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(80, 120, 3), dtype=np.uint8)
    for effect in portal_app.EFFECTS:
        result = effect(image)
        assert result.shape == image.shape
        assert result.dtype == np.uint8
        assert np.isfinite(result.astype(np.float64)).all()
        assert not np.array_equal(result, image)


def test_font_respects_bold_flag():
    if not portal_app.PIL_AVAILABLE or portal_app.FONT_PATH is None:
        pytest.skip("no PIL fonts available")
    bold = portal_app._font(12, bold=True)
    regular = portal_app._font(12)
    assert bold is not None and regular is not None
    assert bold.getname()[1] == "Bold"
    assert regular.getname()[1] == "Book"


def test_fill_window_covers_requested_dimensions():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = portal_app._fill_window(image, 800, 800)
    assert result.shape == (800, 800, 3)


def test_vignette_shape_and_type():
    result = portal_app.make_vignette_layer(320, 180)
    assert result.shape == (180, 320, 3)
    assert result.dtype == np.uint8


def test_quad_smoother_uses_exponential_average():
    smoother = portal_app.QuadSmoother(alpha=0.5)
    first = np.zeros((4, 2), dtype=np.float32)
    second = np.full((4, 2), 10, dtype=np.float32)
    smoother.update(first)
    assert np.allclose(smoother.update(second), 5)


def test_vignette_strength_above_one_matches_full_strength():
    # A strength above 1 drove the layer below zero, which wrapped
    # uint8 (corners came back mid-grey instead of black); it must
    # saturate at full strength.
    full = portal_app.make_vignette_layer(64, 48, strength=1.0)
    over = portal_app.make_vignette_layer(64, 48, strength=2.0)

    assert np.array_equal(over, full)
    assert np.all(over[24, 32] == 255)  # centre stays untouched


def test_vignette_inner_radius_is_clamped():
    # `inner` is the radius where the darkening starts, with a fixed
    # outer radius of 1.6: a negative inner darkened even the centre,
    # and inner >= 1.6 divided by zero (no vignette, plus a
    # RuntimeWarning) or darkened the whole frame uniformly.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        over = portal_app.make_vignette_layer(64, 48, inner=1.6)
    full = portal_app.make_vignette_layer(64, 48, inner=1.5)
    assert np.array_equal(over, full)
    assert np.all(full[24, 32] == 255)  # centre stays untouched

    zero = portal_app.make_vignette_layer(64, 48, inner=0.0)
    negative = portal_app.make_vignette_layer(64, 48, inner=-1.0)
    assert np.array_equal(negative, zero)
    assert np.all(zero[24, 32] >= 254)  # centre (nearly) untouched


def test_quad_smoother_rejects_out_of_range_alpha():
    # An alpha of 0 froze the quad at its first value forever, an
    # alpha above 1 overshot the target (a negative one moved it away
    # from it), and a non-number crashed the update with a bare
    # UFuncTypeError; the smoother is only meaningful for 0 < alpha
    # <= 1, so construction rejects anything else.
    for bad in (0, -0.5, 1.5, float("nan"), "x", None):
        with pytest.raises(ValueError, match="alpha"):
            portal_app.QuadSmoother(alpha=bad)
    assert portal_app.QuadSmoother(alpha=1.0).alpha == 1.0


def test_effects_accept_grayscale_and_bgra_and_return_bgr():
    # The effects disagreed on non-BGR input: grayscale crashed most
    # of them inside cv2, BGRA crashed three while the rest silently
    # returned 3 channels, and pixel_mosaic returned the grayscale
    # shape unchanged (which then failed compositing into a BGR frame).
    rng = np.random.default_rng(1)
    gray = rng.integers(0, 256, size=(80, 120), dtype=np.uint8)
    bgra = rng.integers(0, 256, size=(80, 120, 4), dtype=np.uint8)
    for effect in portal_app.EFFECTS:
        for image in (gray, gray[:, :, None], bgra):
            result = effect(image)
            assert result.shape == (80, 120, 3)
            assert result.dtype == np.uint8


def test_effects_saturate_non_finite_float_pixels():
    # clip() leaves NaN untouched and the uint8 cast of NaN is
    # undefined (and warns on every call); a float frame with
    # NaN/inf pixels must saturate like out-of-range values instead.
    import warnings

    image = np.full((16, 16, 3), np.nan, dtype=np.float64)
    image[0, 0] = np.inf
    image[0, 1] = -np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for effect in portal_app.EFFECTS:
            result = effect(image.copy())
            assert result.shape == image.shape
            assert result.dtype == np.uint8


def test_effects_reject_non_numeric_pixels():
    # A string/object frame died inside clip() with a bare
    # UFuncTypeError/TypeError, and a complex frame silently discarded
    # its imaginary part with a warning; every effect must reject
    # non-real-numeric pixels with a clear ValueError instead.
    for bad in (
        np.array([["a", "b"]]),
        np.array([[object()]], dtype=object),
        np.array([[1 + 2j]]),
        None,
    ):
        for effect in portal_app.EFFECTS:
            with pytest.raises(ValueError, match="numeric pixels"):
                effect(bad)


def test_effects_scale_boolean_mask_frames_to_full_range():
    # A boolean mask cast to uint8 as 0/1, so effects rendered it
    # near-black; True must become 255 (white), False 0.
    image = np.zeros((16, 16), dtype=bool)
    image[:, 8:] = True
    for effect in portal_app.EFFECTS:
        result = effect(image.copy())
        assert result.shape == (16, 16, 3)
        assert result.dtype == np.uint8
    # Duotone maps gray through a LUT: white half must be the light
    # colour, not the near-black a 1-valued pixel produced.
    assert portal_app.EFFECTS[-1](image)[0, 15].max() > 200


def test_vignette_rejects_bad_dimensions():
    # Dimensions went straight into np.mgrid: "10"/None died with a
    # bare AttributeError, -5 with "negative dimensions", 10.5 built
    # an 11-wide layer that would not broadcast against the frame,
    # and an absurd size tried to allocate float32 grids for it.
    for bad in (("10", 10), (None, 10), (-5, 10), (10, 0), (10.5, 10),
                (True, 10), (7681, 10), (10, 4321), (float("nan"), 10)):
        with pytest.raises(ValueError, match="vignette"):
            portal_app.make_vignette_layer(*bad)
    # An integral float size is still a size.
    assert portal_app.make_vignette_layer(64.0, 48.0).shape == (48, 64, 3)
