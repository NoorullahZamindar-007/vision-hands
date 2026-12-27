import pytest

from handportal.cli import parse_args


def test_cli_overrides_runtime_options():
    args = parse_args(["--camera", "2", "--width", "640", "--height", "360", "--windowed"])
    assert (args.camera, args.width, args.height) == (2, 640, 360)
    assert args.windowed is True


def test_cli_rejects_invalid_dimensions():
    with pytest.raises(SystemExit):
        parse_args(["--width", "0"])


def test_cli_rejects_oversized_dimensions():
    # Only "positive" was checked, so --width 100000 reached
    # make_vignette_layer at startup and died allocating a gigantic
    # array instead of failing with a clear usage error.
    with pytest.raises(SystemExit):
        parse_args(["--width", "100000", "--height", "720"])
    with pytest.raises(SystemExit):
        parse_args(["--width", "1280", "--height", "5000"])


def test_cli_accepts_8k_dimensions():
    args = parse_args(["--width", "7680", "--height", "4320"])
    assert (args.width, args.height) == (7680, 4320)


def test_cli_rejects_negative_camera_index():
    with pytest.raises(SystemExit):
        parse_args(["--camera", "-1"])


def test_cli_rejects_camera_index_past_int32():
    # Only "non-negative" was checked, so a pasted/typo'd index past
    # int32 reached cv2.VideoCapture in main() and died with a bare
    # cv2.error traceback instead of a clear usage error (an in-range
    # but absent camera at least gets "Could not open webcam").
    with pytest.raises(SystemExit):
        parse_args(["--camera", str(2**31)])
    with pytest.raises(SystemExit):
        parse_args(["--camera", "999999999999999999999"])
    # Backend-encoded indices (e.g. 700 + device) stay valid.
    assert parse_args(["--camera", "700"]).camera == 700


def test_cli_rejects_out_of_range_pinch_threshold():
    with pytest.raises(SystemExit):
        parse_args(["--pinch-threshold", "0.5"])


def test_cli_rejects_missing_model_file():
    # A typo'd --model path used to silently download a fresh model to the
    # mistyped path instead of failing fast.
    with pytest.raises(SystemExit):
        parse_args(["--model", "no-such-model.task"])


def test_cli_accepts_existing_model_file(tmp_path):
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake-model")
    args = parse_args(["--model", str(model)])
    assert args.model == str(model)


def test_every_cli_option_has_help_text():
    """Every option must document itself in --help.

    --pinch-threshold was the only flag without help text, so
    `handportal --help` left the one tunable users actually adjust
    unexplained (including its 0.005-0.20 range).
    """
    from handportal.cli import build_parser

    parser = build_parser()
    for action in parser._actions:
        if action.dest == "help":
            continue
        assert action.help, f"--{action.dest} has no help text"
