"""Command-line interface for HandPortal."""

import argparse
import os

from . import config


def build_parser():
    parser = argparse.ArgumentParser(description="Stretch visual effects between your fingertips.")
    parser.add_argument("--camera", type=int, default=config.CAM_INDEX, help="camera device index")
    parser.add_argument("--width", type=int, default=config.FRAME_W, help="requested frame width")
    parser.add_argument("--height", type=int, default=config.FRAME_H, help="requested frame height")
    parser.add_argument("--pinch-threshold", type=float, default=config.PINCH_ENTER_THRESHOLD,
                          help="normalized thumb-index distance that counts as a pinch (0.005-0.20)")
    parser.add_argument("--windowed", action="store_true", help="start in a resizable window")
    parser.add_argument("--downscale", action="store_true", help="detect hands at half resolution")
    parser.add_argument("--no-vignette", action="store_true", help="disable the vignette")
    parser.add_argument("--model", help="path to hand_landmarker.task")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("camera index must be non-negative")
    if args.camera > 2**31 - 1:
        # OpenCV takes the index as a C int: a pasted/typo'd value past
        # int32 (e.g. --camera 999999999999999999999) reached
        # cv2.VideoCapture in main() and died with a bare cv2.error
        # traceback instead of the "Could not open webcam" message an
        # in-range but absent camera gets. Reject it as a usage error
        # like the other out-of-range options above.
        parser.error("camera index is too large")
    if args.width <= 0 or args.height <= 0:
        parser.error("width and height must be positive")
    if args.width > 7680 or args.height > 4320:
        # An absurd frame size otherwise reaches make_vignette_layer at
        # startup, which tries to allocate the full frame as float32
        # arrays and dies with an opaque MemoryError instead of a clear
        # usage error. 7680x4320 (8K) is the largest real camera mode.
        parser.error("width and height must be at most 7680x4320")
    if not 0.005 <= args.pinch_threshold <= 0.20:
        parser.error("pinch threshold must be between 0.005 and 0.20")
    if args.model is not None:
        # An explicit --model path is a user choice, not a download target:
        # without this check a typo silently downloads a fresh model to the
        # mistyped path instead of using the intended file.
        model_path = os.path.expanduser(args.model)
        if not os.path.isfile(model_path):
            parser.error(f"model file does not exist: {args.model}")
    return args
