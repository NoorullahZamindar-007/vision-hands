"""Tests for portal_app.main() startup/exit paths, without a webcam.

The live loop itself is covered function by function by the render
tests; this file covers the startup and exit paths: the model
download, the camera, hand detection, and the display window.
"""

from pathlib import Path

import cv2
import numpy as np

import portal_app


class _FakeCapture:
    """A camera that opens, reports 1280x720, then stops returning frames."""

    def __init__(self, index=0):
        self.index = index

    def isOpened(self):
        return True

    def set(self, prop, value):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 1280.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 720.0
        return 0.0

    def read(self):
        return False, None

    def release(self):
        return None


class _FakeLandmarker:
    def close(self):
        return None


def test_camera_stopping_mid_run_exits_nonzero(monkeypatch):
    # A camera that stops returning frames used to exit 0, as if the
    # user had pressed 'q' — while the camera-open failure already
    # returns 1. Supervisors and scripts could not tell the failure
    # apart from a clean quit.
    for name in ("CAM_INDEX", "FRAME_W", "FRAME_H", "FULLSCREEN",
                 "DETECT_DOWNSCALE", "VIGNETTE", "MODEL_PATH"):
        monkeypatch.setattr(portal_app, name, getattr(portal_app, name))
    monkeypatch.setattr(portal_app, "ensure_model_downloaded",
                        lambda: Path("fake.task"))
    monkeypatch.setattr(portal_app, "_detect_screen_resolution",
                        lambda: (1920, 1080))
    monkeypatch.setattr(portal_app.cv2, "VideoCapture", _FakeCapture)
    monkeypatch.setattr(portal_app.cv2, "namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "resizeWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(
        portal_app.mp_vision.HandLandmarker,
        "create_from_options",
        staticmethod(lambda options: _FakeLandmarker()),
    )

    assert portal_app.main(["--windowed"]) == 1


class _FakeFrameCapture(_FakeCapture):
    """A camera that returns one real frame, then stops returning frames."""

    def __init__(self, index=0):
        super().__init__(index)
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.reads == 1:
            return True, np.zeros((720, 1280, 3), dtype=np.uint8)
        return False, None


class _FailingLandmarker:
    def detect_for_video(self, image, timestamp_ms):
        raise RuntimeError("timestamp must be monotonically increasing")

    def close(self):
        return None


def test_detection_failure_mid_run_exits_nonzero(monkeypatch, capsys):
    # A detection failure (a repeated timestamp, a model error) used to
    # kill the app with a bare traceback instead of exiting 1 with a
    # clear message, like the camera failures do.
    for name in ("CAM_INDEX", "FRAME_W", "FRAME_H", "FULLSCREEN",
                 "DETECT_DOWNSCALE", "VIGNETTE", "MODEL_PATH"):
        monkeypatch.setattr(portal_app, name, getattr(portal_app, name))
    monkeypatch.setattr(portal_app, "ensure_model_downloaded",
                        lambda: Path("fake.task"))
    monkeypatch.setattr(portal_app, "_detect_screen_resolution",
                        lambda: (1920, 1080))
    monkeypatch.setattr(portal_app.cv2, "VideoCapture", _FakeFrameCapture)
    monkeypatch.setattr(portal_app.cv2, "namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "resizeWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(
        portal_app.mp_vision.HandLandmarker,
        "create_from_options",
        staticmethod(lambda options: _FailingLandmarker()),
    )

    assert portal_app.main(["--windowed"]) == 1
    assert "Hand detection failed" in capsys.readouterr().out


def test_no_display_window_exits_nonzero(monkeypatch, capsys):
    # On a headless machine (or an OpenCV build without a GUI backend)
    # namedWindow raises cv2.error; like every other startup failure
    # it must exit 1 with a clear message, not a bare traceback.
    for name in ("CAM_INDEX", "FRAME_W", "FRAME_H", "FULLSCREEN",
                 "DETECT_DOWNSCALE", "VIGNETTE", "MODEL_PATH"):
        monkeypatch.setattr(portal_app, name, getattr(portal_app, name))
    monkeypatch.setattr(portal_app, "ensure_model_downloaded",
                        lambda: Path("fake.task"))
    monkeypatch.setattr(portal_app, "_detect_screen_resolution",
                        lambda: (1920, 1080))
    monkeypatch.setattr(portal_app.cv2, "VideoCapture", _FakeFrameCapture)

    def _no_window(*args, **kwargs):
        raise cv2.error("The function is not implemented.")

    monkeypatch.setattr(portal_app.cv2, "namedWindow", _no_window)
    monkeypatch.setattr(portal_app.cv2, "resizeWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(
        portal_app.mp_vision.HandLandmarker,
        "create_from_options",
        staticmethod(lambda options: _FakeLandmarker()),
    )

    assert portal_app.main(["--windowed"]) == 1
    assert "Could not open a display window" in capsys.readouterr().out


def test_model_download_failure_exits_nonzero(monkeypatch, capsys):
    # A model download/checksum failure at startup is the one
    # startup failure main() handles (print + return 1) that had no
    # regression test, while the camera, detection and display
    # failures above all do — a future refactor could silently turn
    # it back into a bare traceback at launch.
    def _failing_download():
        raise RuntimeError("Could not download the hand model.")

    monkeypatch.setattr(portal_app, "ensure_model_downloaded", _failing_download)

    assert portal_app.main(["--windowed"]) == 1
    assert "Startup error" in capsys.readouterr().out


class _TwoFrameCapture(_FakeCapture):
    """A camera that returns two real frames, then stops returning frames."""

    def __init__(self, index=0):
        super().__init__(index)
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.reads <= 2:
            return True, np.zeros((720, 1280, 3), dtype=np.uint8)
        return False, None


class _NoHandsLandmarker:
    """A landmarker that detects successfully but sees no hands."""

    def detect_for_video(self, image, timestamp_ms):
        from types import SimpleNamespace

        return SimpleNamespace(hand_landmarks=[])

    def close(self):
        return None


def _run_main_with_keys(monkeypatch, keys, landmarker=None, capture=_TwoFrameCapture):
    # Drive main() through two frames, feeding it the given waitKey
    # sequence (e.g. [ord("f"), ord("q")]), and return its exit code.
    for name in ("CAM_INDEX", "FRAME_W", "FRAME_H", "FULLSCREEN",
                 "DETECT_DOWNSCALE", "VIGNETTE", "MODEL_PATH"):
        monkeypatch.setattr(portal_app, name, getattr(portal_app, name))
    monkeypatch.setattr(portal_app, "ensure_model_downloaded",
                        lambda: Path("fake.task"))
    monkeypatch.setattr(portal_app, "_detect_screen_resolution",
                        lambda: (1920, 1080))
    monkeypatch.setattr(portal_app.cv2, "VideoCapture", capture)
    monkeypatch.setattr(portal_app.cv2, "namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "resizeWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(portal_app.cv2, "imshow", lambda *args, **kwargs: None)
    key_iter = iter(keys)
    monkeypatch.setattr(portal_app.cv2, "waitKey", lambda *args, **kwargs: next(key_iter))
    monkeypatch.setattr(
        portal_app.mp_vision.HandLandmarker,
        "create_from_options",
        staticmethod(lambda options: landmarker or _NoHandsLandmarker()),
    )
    return portal_app.main(["--windowed"])


def test_failed_fullscreen_toggle_stays_windowed(monkeypatch, capsys):
    # The 'f' handler used to flip the fullscreen flag before calling
    # setWindowProperty, so a backend that rejects the switch left the
    # app believing it was fullscreen — and printing "Fullscreen: ON" —
    # while the window stayed windowed. The flag must only flip once
    # the window actually changed mode.
    def _no_fullscreen(*args, **kwargs):
        raise RuntimeError("fullscreen not supported by this backend")

    monkeypatch.setattr(portal_app.cv2, "setWindowProperty", _no_fullscreen)

    assert _run_main_with_keys(monkeypatch, [ord("f"), ord("q")]) == 0
    out = capsys.readouterr().out
    assert "Fullscreen: OFF" in out
    assert "Fullscreen: ON" not in out


def test_successful_fullscreen_toggle_reports_on(monkeypatch, capsys):
    # The companion to the failure case above: when the switch
    # succeeds, the flag flips and the printed state says ON.
    monkeypatch.setattr(portal_app.cv2, "setWindowProperty",
                        lambda *args, **kwargs: None)

    assert _run_main_with_keys(monkeypatch, [ord("f"), ord("q")]) == 0
    assert "Fullscreen: ON" in capsys.readouterr().out


def test_fps_hud_reports_real_rate_on_slow_frames(monkeypatch):
    # dt is capped at 0.1s for animation; that cap used to feed the
    # FPS accumulator too, so at a real 2 FPS the HUD claimed 10.
    times = iter([0.0, 0.5, 1.0])
    monkeypatch.setattr(portal_app.time, "perf_counter", lambda: next(times))
    monkeypatch.setattr(portal_app, "PIL_AVAILABLE", True)
    # The fake landmarker ignores the image; building a real
    # MediaPipe Image needs native libs this test does not.
    monkeypatch.setattr(portal_app.mp, "Image", lambda **kwargs: object())
    seen = []
    monkeypatch.setattr(
        portal_app, "build_fps_pill",
        lambda fps: seen.append(fps) or None,
    )

    assert _run_main_with_keys(monkeypatch, [ord("x"), ord("q")]) == 0
    assert seen[-1] == 2.0


class _RecordingLandmarker(_NoHandsLandmarker):
    """A no-hands landmarker that records the VIDEO-mode timestamps."""

    def __init__(self):
        self.timestamps = []

    def detect_for_video(self, image, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        return super().detect_for_video(image, timestamp_ms)


def test_video_timestamps_increase_even_within_one_millisecond(monkeypatch):
    # VIDEO mode rejects a non-increasing timestamp, but truncating
    # the frame time to whole ms repeats the previous value whenever
    # two frames land inside the same millisecond — a fast frame then
    # killed the app through the detection-failure exit instead of
    # just stepping the timestamp past the last one handed out.
    times = iter([0.0, 0.0004, 0.0008])
    monkeypatch.setattr(portal_app.time, "perf_counter", lambda: next(times))
    # The fake landmarker ignores the image; building a real
    # MediaPipe Image needs native libs this test does not.
    monkeypatch.setattr(portal_app.mp, "Image", lambda **kwargs: object())
    landmarker = _RecordingLandmarker()

    assert _run_main_with_keys(
        monkeypatch, [ord("x"), ord("q")], landmarker=landmarker
    ) == 0
    assert landmarker.timestamps == [0, 1]


class _GrayFrameCapture(_TwoFrameCapture):
    """A grayscale camera: frames arrive single-channel, not BGR."""

    def read(self):
        self.reads += 1
        if self.reads <= 2:
            return True, np.zeros((720, 1280), dtype=np.uint8)
        return False, None


class _BgraFrameCapture(_TwoFrameCapture):
    """A virtual camera delivering BGRA frames instead of BGR."""

    def read(self):
        self.reads += 1
        if self.reads <= 2:
            return True, np.zeros((720, 1280, 4), dtype=np.uint8)
        return False, None


class _EmptyFrameCapture(_FakeCapture):
    """A disconnecting camera reporting success with no pixels."""

    def read(self):
        return True, np.zeros((0, 0, 3), dtype=np.uint8)


def test_grayscale_and_bgra_camera_frames_are_normalised(monkeypatch):
    # The render pipeline assumes 3-channel BGR: a BGRA frame used to
    # die in the vignette multiply and a grayscale frame compositing
    # the HUD, so both must be converted at capture and run cleanly.
    monkeypatch.setattr(portal_app.mp, "Image", lambda **kwargs: object())
    for capture in (_GrayFrameCapture, _BgraFrameCapture):
        assert _run_main_with_keys(
            monkeypatch, [ord("x"), ord("q")], capture=capture
        ) == 0


def test_empty_camera_frame_exits_nonzero(monkeypatch, capsys):
    # A backend reporting success with an empty frame (camera
    # disconnecting) used to crash in cvtColor instead of taking the
    # camera-failure exit a failed read already takes.
    monkeypatch.setattr(portal_app.mp, "Image", lambda **kwargs: object())

    assert _run_main_with_keys(
        monkeypatch, [ord("q")], capture=_EmptyFrameCapture
    ) == 1
    assert "Camera stopped returning frames" in capsys.readouterr().out


class _UnknownSizeCapture(_FakeCapture):
    """A camera whose backend reports NaN instead of a frame size."""

    modes = []

    def __init__(self, index=0):
        super().__init__(index)
        type(self).modes = []

    def set(self, prop, value):
        type(self).modes.append((prop, value))
        return True

    def get(self, prop):
        return float("nan")


def test_unknown_camera_size_tries_fallback_modes_instead_of_crashing(monkeypatch, capsys):
    # Some backends report NaN (or inf) from cap.get() when they do
    # not know the frame size: int() on that raised ValueError and
    # crashed startup on the first requested mode, before the
    # fallback modes were ever tried. An unknown size must read as
    # "not the requested mode" so every fallback is attempted, and
    # the run then takes the normal camera-failure exit when the
    # camera returns no frames.
    assert portal_app._capture_dimension(float("nan")) == 0
    assert portal_app._capture_dimension(float("inf")) == 0
    assert portal_app._capture_dimension(None) == 0
    assert portal_app._capture_dimension(1280.0) == 1280
    assert portal_app._capture_dimension(-1.0) == -1

    for name in ("CAM_INDEX", "FRAME_W", "FRAME_H", "FULLSCREEN",
                 "DETECT_DOWNSCALE", "VIGNETTE", "MODEL_PATH"):
        monkeypatch.setattr(portal_app, name, getattr(portal_app, name))
    monkeypatch.setattr(portal_app, "ensure_model_downloaded",
                        lambda: Path("fake.task"))
    monkeypatch.setattr(portal_app, "_detect_screen_resolution",
                        lambda: (1920, 1080))
    monkeypatch.setattr(portal_app.cv2, "VideoCapture", _UnknownSizeCapture)
    monkeypatch.setattr(portal_app.cv2, "namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "resizeWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(portal_app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(
        portal_app.mp_vision.HandLandmarker,
        "create_from_options",
        staticmethod(lambda options: _FakeLandmarker()),
    )

    assert portal_app.main(["--windowed"]) == 1
    # Width+height set for each of the four requested modes.
    assert len(_UnknownSizeCapture.modes) == 8
    assert "Camera feed: 0x0" in capsys.readouterr().out


def test_parse_resolution_token_rejects_absurd_sizes():
    # A garbled probe line must skip to the next fallback, not abort
    # the probe (int-string digit limit) or seed a nonexistent window.
    assert portal_app._parse_resolution_token("1920x1080i") == (1920, 1080)
    assert portal_app._parse_resolution_token("999999999x999999999") is None
    assert portal_app._parse_resolution_token("9" * 5000 + "x1080") is None
    assert portal_app._parse_resolution_token(None) is None
    assert portal_app._parse_resolution_token("0x1080") is None


def test_capture_dimension_rejects_absurd_finite_values():
    assert portal_app._capture_dimension(1e30) == 0
    assert portal_app._capture_dimension(True) == 0
    assert portal_app._capture_dimension(7680.0) == 7680
    # The negative side was uncapped: -1e30 int()ed to a 31-digit
    # negative "dimension" in the startup log. -1 stays the unknown
    # sentinel; anything below it is unknown (0), not a size.
    assert portal_app._capture_dimension(-1e30) == 0
    assert portal_app._capture_dimension(-99999.0) == 0
    assert portal_app._capture_dimension(-1.0) == -1
