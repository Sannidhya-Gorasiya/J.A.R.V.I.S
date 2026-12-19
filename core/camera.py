"""
One webcam, several readers.

On Windows a DirectShow camera can usually be opened by only one
VideoCapture at a time. The live feed in the HUD holds it while it is showing,
so anything else that wants a frame (face recognition, vision) asks here
first: if the stream published a frame in the last moment, that frame is used;
otherwise the camera is opened briefly, read, and released.
"""
from __future__ import annotations

import os
import platform
import threading
import time

# Media Foundation's hardware transforms made the first open of this webcam
# take ~40 s; without them it opens in under a second. OpenCV reads this on
# its first MSMF open, and the hand-tracking worker inherits it.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import numpy as np

_lock = threading.Lock()
_latest: np.ndarray | None = None
_latest_t = 0.0


def publish(frame) -> None:
    """Called by the live stream for every frame it reads (BGR ndarray)."""
    global _latest, _latest_t
    if frame is None:
        return
    with _lock:
        _latest = frame
        _latest_t = time.monotonic()


def latest(max_age: float = 0.6):
    """The newest streamed frame if it is fresh, else None."""
    with _lock:
        if _latest is not None and time.monotonic() - _latest_t <= max_age:
            return _latest.copy()
    return None


# Asked for in order. Left alone, DirectShow opens most webcams at 640x480,
# which is what made the feed and the vision frames look soft. MJPG is what
# lets USB webcams deliver 720p/1080p at full frame rate.
_HQ_MODES = ((1920, 1080), (1280, 720))


def open_msmf(idx: int, w: int, h: int):
    """Windows only: open the webcam through Media Foundation, asking for w x h
    (the camera falls back to its nearest real mode). DirectShow won't switch
    this camera to MJPG, so it is stuck at 640x480, or 720p at 8-15 fps; MSMF
    gives 720p at 30. The size only takes when passed at open time.
    Returns an opened capture, or None."""
    if platform.system() != "Windows":
        return None
    import cv2
    try:
        cap = cv2.VideoCapture(idx, cv2.CAP_MSMF,
                               [cv2.CAP_PROP_FRAME_WIDTH, w, cv2.CAP_PROP_FRAME_HEIGHT, h])
    except Exception:
        return None
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def open_capture(idx: int, backend: int | None = None):
    """Open the webcam at the best resolution it offers. Returns an opened
    cv2.VideoCapture, or None."""
    import cv2
    cap = open_msmf(idx, *_HQ_MODES[0])
    if cap is not None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        cap.release()
        return None
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    for w, h in _HQ_MODES:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) >= w * 0.9:
            break
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    try:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    except Exception:
        pass
    return cap


def settle(cap, seconds: float = 1.0) -> None:
    """Read and drop frames for a moment so auto-exposure, white balance and
    focus settle — the first frames out of a webcam are dark and blurry."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        cap.read()


def grab_frames(n: int = 1, interval: float = 0.15, warmup: int = 8,
                wait_stream: float = 0.0) -> list:
    """Return up to n BGR frames. Uses the live stream when it is running.

    `wait_stream` — seconds to wait for a stream that was just started to
    deliver its first frame, instead of racing it for the device."""
    frames = []
    deadline = time.monotonic() + wait_stream
    while latest() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    if latest() is not None:
        for i in range(n):
            f = latest()
            if f is not None:
                frames.append(f)
            if i < n - 1:
                time.sleep(interval)
        if frames:
            return frames

    import cv2
    from actions.screen_processor import _cv2_backend, _get_camera_index

    idx = _get_camera_index()
    cap = open_capture(idx, _cv2_backend())
    if cap is None:
        raise RuntimeError(f"Camera {idx} could not be opened.")
    try:
        settle(cap, max(0.8, warmup * 0.05))
        for i in range(n):
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(f)
            if i < n - 1:
                time.sleep(interval)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError("Camera returned no frame.")
    return frames
