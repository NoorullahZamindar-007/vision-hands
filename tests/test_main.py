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


def _run_main_with_keys(monkeypatch, keys, landmarker=None):
    # Drive main() through two frames, feeding it the given waitKey
    # sequence (e.g. [ord("f"), ord("q")]), and return its exit code.
    for name in ("CAM_INDEX", "FRAME_W", "FRAME_H", "FULLSCREEN",
                 "DETECT_DOWNSCALE", "VIGNETTE", "MODEL_PATH"):
        monkeypatch.setattr(portal_app, name, getattr(portal_app, name))
    monkeypatch.setattr(portal_app, "ensure_model_downloaded",
                        lambda: Path("fake.task"))
    monkeypatch.setattr(portal_app, "_detect_screen_resolution",
                        lambda: (1920, 1080))
    monkeypatch.setattr(portal_app.cv2, "VideoCapture", _TwoFrameCapture)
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
