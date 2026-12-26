"""Safe acquisition of the MediaPipe hand landmark model."""

import http.client
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from hashlib import sha256
from pathlib import Path

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

# The real model is ~7 MB (README). Cap the download well above it so
# a misbehaving server — or a wrong url passed to ensure_model — cannot
# stream unbounded bytes to disk until it fills. The checksum below
# verifies content, not size.
MAX_MODEL_BYTES = 64 * 1024 * 1024


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(path, url=MODEL_URL, expected_sha256=MODEL_SHA256):
    """Return a verified model path, downloading atomically when absent."""
    # A None/non-path value (a caller passing a config value that never
    # loaded) used to die inside Path() with a bare TypeError instead
    # of the friendly RuntimeError every other startup failure in this
    # module reports; fail that way without attempting a download.
    try:
        target = Path(path)
    except TypeError as exc:
        raise RuntimeError("Model path must be a file path.") from exc
    # A digest copied from a checksum tool is often uppercase (or
    # padded with whitespace): comparing it verbatim rejected a
    # perfectly valid existing model as corrupt. Normalise it, and
    # reject a value that is not a SHA-256 digest at all up front —
    # otherwise a malformed expected value was only discovered after
    # downloading the whole model, as a misleading checksum failure.
    if not isinstance(expected_sha256, str):
        raise RuntimeError("Expected model checksum must be a 64-character hex SHA-256 digest.")
    expected_sha256 = expected_sha256.strip().lower()
    if len(expected_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in expected_sha256
    ):
        raise RuntimeError("Expected model checksum must be a 64-character hex SHA-256 digest.")
    if target.exists():
        if not target.is_file():
            raise RuntimeError(f"Model path is not a file: {target}.")
        # The checksum read used to sit outside the friendly-error
        # handling below, so an unreadable model file escaped as a bare
        # OSError traceback at startup instead of a clear message.
        try:
            digest = file_sha256(target)
        except OSError as exc:
            raise RuntimeError(
                f"Could not read the hand model at {target}. "
                "Check permissions, or delete it and retry."
            ) from exc
        if digest != expected_sha256:
            raise RuntimeError(f"Model checksum failed: {target}. Delete it and retry.")
        return target
    # Same for the parent directory: an uncreatable folder escaped as a
    # bare OSError instead of the "Could not download..." message.
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"Could not create the model directory {target.parent}. "
            f"Check permissions or place the model at {target}."
        ) from exc
    # A None/non-string URL (a caller passing url=None, or a config
    # value that never loaded) used to die inside urlopen with a bare
    # AttributeError ("'NoneType' object has no attribute 'timeout'")
    # instead of the friendly download error below; fail that way
    # without retrying a value that cannot work.
    if not isinstance(url, str) or not url.strip():
        raise RuntimeError(
            f"Could not download the hand model. Check your connection or place it at {target}."
        )
    # urlopen happily opens more than HTTP: a file:// URL read a local
    # file off disk (only the checksum stopped it being installed as
    # the model), and ftp:// went to the network stack too. The model
    # only ever comes over HTTP(S), so reject any other scheme — and
    # a hostless/malformed URL — up front instead of retrying a value
    # that cannot work. A whitespace-padded URL (pasted, like the
    # checksum above) is stripped rather than failing in urlopen.
    url = url.strip()
    try:
        parsed = urllib.parse.urlparse(url)
        # Reading .port validates it: a non-numeric or out-of-range
        # port raises ValueError here instead of inside urlopen, where
        # it was retried once (sleep included) before failing — a
        # value that cannot work should fail up front like the other
        # malformed URLs. urlparse itself raises the same ValueError
        # for an invalid IPv6 literal ("https://[::1/model.task"),
        # which used to escape as a bare traceback instead of the
        # friendly download error every other bad URL reports.
        port = parsed.port
    except ValueError:
        raise RuntimeError(
            f"Could not download the hand model. Check your connection or place it at {target}."
        ) from None
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc or port == 0:
        raise RuntimeError(
            f"Could not download the hand model. Check your connection or place it at {target}."
        )
    temporary = None
    try:
        for attempt in (1, 2):
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False) as out:
                    temporary = Path(out.name)
                    with urllib.request.urlopen(url, timeout=30) as response:
                        total = 0
                        while chunk := response.read(1024 * 1024):
                            total += len(chunk)
                            if total > MAX_MODEL_BYTES:
                                # A RuntimeError bypasses the retry
                                # handler below (it only retries OSError,
                                # URLError, HTTPException and ValueError):
                                # an oversized stream will not shrink on
                                # retry, and the finally still deletes
                                # the temp file.
                                raise RuntimeError(
                                    "Downloaded hand model is larger than expected "
                                    f"({MAX_MODEL_BYTES // (1024 * 1024)} MB); refusing to save it."
                                )
                            out.write(chunk)
                break
            except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError) as exc:
                # A connection that drops mid-download raises IncompleteRead
                # (an HTTPException, not a URLError). One brief network blip
                # at startup used to abort the app, even though the download
                # is atomic and checksum-verified, so it is safe to retry
                # once after a short pause before giving up. A malformed URL
                # raises ValueError from urlopen ("unknown url type") instead
                # of a URLError, so without it a bad URL escaped as a bare
                # traceback rather than the "Could not download" error.
                if temporary is not None and temporary.exists():
                    temporary.unlink()
                    temporary = None
                if attempt == 2:
                    raise RuntimeError(
                        f"Could not download the hand model. Check your connection or place it at {target}."
                    ) from exc
                time.sleep(2)
        # The checksum read and the install below used to sit outside
        # the friendly-error handling, so an unreadable temp file (or
        # a failed move into place) escaped as a bare OSError
        # traceback at startup instead of a clear message — the same
        # class of failure the existing-file path above already wraps.
        try:
            if file_sha256(temporary) != expected_sha256:
                raise RuntimeError("Downloaded MediaPipe model failed checksum verification.")
            temporary.replace(target)
        except OSError as exc:
            raise RuntimeError(
                f"Could not install the downloaded hand model at {target}. "
                "Check permissions and retry."
            ) from exc
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return target
