"""
Hand tracking for the HUD — the sphere follows your hands.

The webcam and MediaPipe's hand landmarker run in a separate worker process
(`python -m core.hands --worker`). They used to run on a thread here, but the
HUD's QPainter calls and MediaPipe's inference both hold the GIL, so whenever
the HUD was animating the tracker dropped from 30 to ~12 results a second — the
lag you could see. In its own process the tracker keeps the camera's full rate
no matter how busy the UI is.

The worker writes each frame it processes into shared memory and sends the raw
landmarks down its stdout; a light thread here picks them up, smooths them,
works out grabs, and keeps the latest result where the HUD can read it without
waiting.

The camera is shared, not taken: every frame the worker reads is published
through core.camera, so vision and face recognition keep working while hands
are tracked (they take the published frame instead of opening the device, which
DirectShow would refuse while the worker holds it). When the HUD's live camera
feed is showing, it reads the same published frames.

The model (memory/hands/models/hand_landmarker.task) is downloaded on first use
if it is missing. If MediaPipe or the camera is unavailable the tracker simply
reports no hands — the HUD never depends on it.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

_BASE_DIR  = Path(__file__).resolve().parent.parent
MODEL_PATH = _BASE_DIR / "memory" / "hands" / "models" / "hand_landmarker.task"
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/latest/hand_landmarker.task")

# Landmark indices (MediaPipe hand model).
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP = 0, 4, 5, 8, 9
TIPS = (4, 8, 12, 16, 20)
# Bones, for drawing the skeleton.
BONES = ((0, 1), (1, 2), (2, 3), (3, 4),
         (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))

# Fallback grab test (on-screen pinch against palm size), used only when a
# result carries no world landmarks; see _PINCH_ON_M for the normal one.
_GRAB_ON, _GRAB_OFF = 0.36, 0.50

# Shared-memory frame slots. The worker rotates through them so the one the
# HUD is copying out is never the one being written.
_SLOTS = 3
_SLOT_BYTES = 1920 * 1080 * 3


class Hand:
    """One tracked hand, in mirrored (selfie-view) normalised coordinates."""
    __slots__ = ("pts", "grab", "centre", "pinch_pt", "vel")

    def __init__(self, pts, grab, centre, pinch_pt, vel=None):
        self.pts = pts            # 21 (x, y), 0..1, x mirrored
        self.grab = grab          # bool
        self.centre = centre      # palm centre (x, y)
        self.pinch_pt = pinch_pt  # midpoint of thumb and index tips
        self.vel = vel or [(0.0, 0.0)] * len(pts)   # per point, units/s

    def pts_at(self, lead: float) -> list:
        """The points pushed `lead` seconds ahead along their velocity."""
        return [(x + vx * lead, y + vy * lead)
                for (x, y), (vx, vy) in zip(self.pts, self.vel)]


def _dist(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


class _OneEuro:
    """One Euro filter over a flat list of values: heavy smoothing while the
    hand is still (kills jitter), almost none while it moves fast (no lag)."""
    __slots__ = ("x", "dx", "t")

    MIN_CUTOFF, BETA, D_CUTOFF = 1.2, 18.0, 1.0

    def __init__(self):
        self.x = None
        self.dx = None
        self.t = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * 3.14159265 * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, vals: list[float], t: float) -> list[float]:
        if self.x is None or t - self.t > 0.3:
            self.x, self.dx, self.t = list(vals), [0.0] * len(vals), t
            return self.x
        dt = max(1e-3, t - self.t)
        self.t = t
        ad = self._alpha(self.D_CUTOFF, dt)
        out = []
        for i, v in enumerate(vals):
            d = (v - self.x[i]) / dt
            self.dx[i] += (d - self.dx[i]) * ad
            a = self._alpha(self.MIN_CUTOFF + self.BETA * abs(self.dx[i]), dt)
            self.x[i] += (v - self.x[i]) * a
            out.append(self.x[i])
        return out


# Pinch, in metres between the thumb and index tips. Measured on MediaPipe's
# world landmarks, so it reads the same however the hand is turned and however
# far it is from the camera — the old on-screen ratio broke when the palm was
# side-on, because the palm looked short. Two thresholds so a pinch hovering at
# the boundary does not flicker.
_PINCH_ON_M, _PINCH_OFF_M = 0.040, 0.058
# A pinch change must hold for this many frames before it counts: one noisy
# frame no longer drops a turn or a zoom halfway through.
_GRAB_FRAMES = 2
# A hand MediaPipe misses for a frame or two is held where it was for this long
# instead of vanishing, so a single dropped detection does not end a gesture.
_COAST = 0.25
# Furthest (in frame widths) a hand's palm can move between results and still
# be the same hand.
_MATCH_DIST = 0.30


class _Track:
    """One hand followed across results. MediaPipe returns hands in no fixed
    order, so smoothing and pinch state are kept per hand, matched by position —
    they used to be per list index and swapped hands whenever the order did."""
    __slots__ = ("flt", "grab", "pending", "seen", "hand")

    def __init__(self):
        self.flt = _OneEuro()
        self.grab = False
        self.pending = 0
        self.seen = 0.0
        self.hand: Hand | None = None


def _palm(flat) -> tuple[float, float]:
    return ((flat[2 * WRIST] + flat[2 * INDEX_MCP] + flat[34]) / 3,
            (flat[2 * WRIST + 1] + flat[2 * INDEX_MCP + 1] + flat[35]) / 3)


class HandTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self._hands: list[Hand] = []
        self._hands_t = 0.0
        self._tracks: list[_Track] = []
        self._run = threading.Event()
        self._paused = False
        self._proc: subprocess.Popen | None = None
        self._shm = None
        self._thread: threading.Thread | None = None
        self._resync_t = 0.0
        self.error = ""
        self.fps = 0.0            # tracking results per second, for the HUD

    # ── control ─────────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            if self._run.is_set():
                return
            # Still shutting down from a stop(); let it finish first.
            self._thread.join(timeout=3.0)
        self._run.set()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="hand-tracker")
        self._thread.start()

    def prewarm(self) -> None:
        """Start the worker with the camera closed: MediaPipe and the model load
        now, so turning tracking on later only has to open the camera. Nothing
        touches the camera until set_paused(False)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._paused = True
        self.start()

    def stop(self) -> None:
        self._run.clear()
        self._send("Q")
        with self._lock:
            self._hands = []

    def set_paused(self, paused: bool) -> None:
        """Paused while the HUD is hidden: the camera is released so its light
        goes off and no CPU is spent on frames nobody can see."""
        if paused == self._paused:
            return
        self._paused = paused
        if paused:
            with self._lock:
                self._hands = []
        # Lost if the worker is still starting; _run_worker compares the
        # worker's own state against _paused and resends.
        self._send("P" if paused else "R")

    @property
    def running(self) -> bool:
        return (self._run.is_set() and self._proc is not None
                and self._proc.poll() is None)

    def hands(self, max_age: float = 0.35) -> list[Hand]:
        """The latest hands, or [] if the last result is stale."""
        with self._lock:
            if time.monotonic() - self._hands_t > max_age:
                return []
            return list(self._hands)

    @property
    def sample_t(self) -> float:
        """monotonic time of the latest tracking result."""
        with self._lock:
            return self._hands_t

    # ── worker process ──────────────────────────────────────────────────────
    def _send(self, cmd: str) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.write(cmd + "\n")
            proc.stdin.flush()
        except Exception:
            pass

    def _loop(self) -> None:
        """Keep a worker running for as long as tracking is wanted. A worker
        that died — a MediaPipe error, a driver crash — used to leave tracking
        dead until relaunch while the HUD still showed it on."""
        backoff = 1.0
        while self._run.is_set():
            t0 = time.monotonic()
            self._run_worker()
            if not self._run.is_set():
                break
            if time.monotonic() - t0 > 30:
                backoff = 1.0
            print(f"[Hands] worker stopped — restarting in {backoff:.0f}s")
            end = time.monotonic() + backoff
            while self._run.is_set() and time.monotonic() < end:
                time.sleep(0.1)
            backoff = min(backoff * 2, 15.0)

    def _run_worker(self) -> None:
        import numpy as np
        from multiprocessing import shared_memory
        from core import camera as shared_camera

        try:
            self._shm = shared_memory.SharedMemory(create=True,
                                                   size=_SLOTS * _SLOT_BYTES)
            self._proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "core.hands", "--worker",
                 self._shm.name, "1" if self._paused else "0"],
                cwd=str(_BASE_DIR), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        except Exception as e:
            self.error = f"hand tracking unavailable: {e}"
            print(f"[Hands] {self.error}")
            self._close()
            return

        slots = np.ndarray((_SLOTS * _SLOT_BYTES,), np.uint8, self._shm.buf)
        try:
            for line in self._proc.stdout:
                if not self._run.is_set():
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if "err" in msg:
                    self.error = msg["err"]
                    print(f"[Hands] {self.error}")
                    continue
                if "paused" in msg:
                    # Heartbeat from a paused worker. If we want it running,
                    # the resume was lost (sent while it was starting): resend.
                    if not self._paused:
                        self._send("R")
                    continue
                self.error = ""
                h, w, k = msg["h"], msg["w"], msg["k"]
                n = h * w * 3
                if n <= _SLOT_BYTES:
                    off = k * _SLOT_BYTES
                    shared_camera.publish(slots[off:off + n].reshape(h, w, 3).copy())
                if self._paused:
                    now = time.monotonic()
                    if now - self._resync_t > 0.5:     # a lost pause: resend
                        self._resync_t = now
                        self._send("P")
                    continue
                hands = self._read(msg["hands"], msg.get("pinch"))
                self.fps = msg.get("fps", self.fps)
                with self._lock:
                    self._hands = hands
                    self._hands_t = time.monotonic()
        except Exception as e:
            self.error = str(e)
            print(f"[Hands] stopped: {e}")
        finally:
            del slots      # the shared memory cannot close while a view is alive
            self._close()

    def _close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.stdin.write("Q\n")
                    proc.stdin.flush()
                    proc.wait(timeout=2.0)
            except Exception:
                pass
            if proc.poll() is None:
                proc.kill()
        if self._shm is not None:
            try:
                self._shm.close()
                self._shm.unlink()
            except Exception:
                pass
            self._shm = None
        with self._lock:
            self._hands = []
        self._tracks = []

    def _read(self, raw: list[list[float]], pinches=None) -> list[Hand]:
        """Raw landmarks (flat x, y per hand, already mirrored) to Hands."""
        now = time.monotonic()
        pinches = list(pinches or [])
        pinches += [None] * (len(raw) - len(pinches))

        # Match each detection to the nearest hand already being followed.
        palms = [_palm(f) for f in raw]
        pairs = sorted((_dist(t.hand.centre, palms[ci]), ti, ci)
                       for ti, t in enumerate(self._tracks) if t.hand is not None
                       for ci in range(len(raw)))
        used_t, match = set(), {}
        for d, ti, ci in pairs:
            if d > _MATCH_DIST or ti in used_t or ci in match:
                continue
            used_t.add(ti)
            match[ci] = self._tracks[ti]

        tracks: list[_Track] = []
        for ci, flat in enumerate(raw):
            t = match.get(ci) or _Track()
            self._update(t, flat, pinches[ci], now)
            tracks.append(t)

        # Hands just missed coast for a moment — never more than two in all,
        # so a hand re-found somewhere else does not show up twice.
        for ti, t in enumerate(self._tracks):
            if ti in used_t or len(tracks) >= 2 or now - t.seen > _COAST:
                continue
            h = t.hand
            t.hand = Hand(h.pts, h.grab, h.centre, h.pinch_pt)   # held still
            tracks.append(t)

        self._tracks = tracks
        return [t.hand for t in tracks]

    @staticmethod
    def _update(t: _Track, flat: list[float], pinch_m, now: float) -> None:
        flat = t.flt(flat, now)
        pts = list(zip(flat[0::2], flat[1::2]))
        vel = list(zip(t.flt.dx[0::2], t.flt.dx[1::2]))
        if pinch_m is not None:
            closed = pinch_m < (_PINCH_OFF_M if t.grab else _PINCH_ON_M)
        else:      # no world landmarks: fall back to the on-screen ratio
            palm = max(1e-4, _dist(pts[WRIST], pts[MIDDLE_MCP]))
            ratio = _dist(pts[THUMB_TIP], pts[INDEX_TIP]) / palm
            closed = ratio < (_GRAB_OFF if t.grab else _GRAB_ON)
        if closed != t.grab:
            t.pending += 1
            if t.pending >= _GRAB_FRAMES:
                t.grab, t.pending = closed, 0
        else:
            t.pending = 0
        centre = ((pts[WRIST][0] + pts[INDEX_MCP][0] + pts[17][0]) / 3,
                  (pts[WRIST][1] + pts[INDEX_MCP][1] + pts[17][1]) / 3)
        pinch_pt = ((pts[THUMB_TIP][0] + pts[INDEX_TIP][0]) / 2,
                    (pts[THUMB_TIP][1] + pts[INDEX_TIP][1]) / 2)
        t.hand = Hand(pts, t.grab, centre, pinch_pt, vel)
        t.seen = now


# ── the worker (runs in its own process) ────────────────────────────────────
def _make_landmarker():
    from mediapipe.tasks.python import BaseOptions, vision
    if not MODEL_PATH.exists():
        import urllib.request
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(MODEL_PATH)
    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        # Lower than MediaPipe's defaults: a hand is found sooner as it enters
        # and kept through fast moves and dim light instead of being dropped
        # and re-detected. False hands are rare at these values.
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.4,
    )
    return vision.HandLandmarker.create_from_options(opts)


# Tried largest first: the first mode the camera really delivers at a usable
# frame rate wins, so the live feed and vision get the camera's full picture.
# Tracking is unaffected by the size — each frame is shrunk to 640 wide for
# MediaPipe below. Only if no large mode keeps up do smaller ones get a turn.
_CAM_MODES = ((1920, 1080), (1280, 720), (640, 480), (640, 360), (320, 240))
_CAM_FPS = 60
_MIN_FPS = 24    # good enough to track; most webcams top out at 30 anyway
_MODE_VERSION = 3   # bump to make every saved camera_mode.json re-probe


def _open_mode(idx: int, w: int, h: int, plain: bool = False):
    """plain: leave the camera's own format and frame rate alone (only the
    size), for cameras that are no faster with MJPG — see _open_camera."""
    import cv2
    from core.camera import open_msmf
    # Media Foundation first: it is the only way this camera gives 720p at
    # 30 fps. Exposure stays on auto there — a manual value set through MSMF
    # stuck in the driver and left the picture black.
    cap = open_msmf(idx, w, h)
    if cap is not None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        return None
    # MJPG is what lets webcams run at full rate over DirectShow (raw YUY2
    # often drops to 15), and a one-frame buffer stops the driver queueing
    # up frames that are already out of date.
    #
    # Each change makes DirectShow rebuild its graph (~0.4-0.8 s apiece), so a
    # setting the camera already has is left alone — opening the camera, and
    # so turning tracking on, took over 3 s when every one was re-applied.
    def put(prop, val):
        if abs(cap.get(prop) - val) > 0.5:
            cap.set(prop, val)
    if not plain:
        put(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    put(cv2.CAP_PROP_FRAME_WIDTH, w)
    put(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if not plain:
        put(cv2.CAP_PROP_FPS, _CAM_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    # In a dim room auto-exposure stretches each frame to ~130 ms and the
    # camera falls to 7.5 fps. A fixed 1/32 s exposure keeps the full frame
    # rate; _Brighten makes up the lost light. DirectShow only (the values
    # below are its encoding), and _release() hands auto back.
    if cap.getBackendName() == "DSHOW":
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # manual
        cap.set(cv2.CAP_PROP_EXPOSURE, _EXPOSURE)
    return cap


_EXPOSURE = -5   # 2^-5 s ≈ 31 ms, the longest that still fits in a 30 fps frame


def _release(cap) -> None:
    """Release, handing exposure back to auto first: the driver keeps the
    setting after we let go, and other apps (Zoom, Camera) would be left dark."""
    import cv2
    try:
        if cap.getBackendName() == "DSHOW":
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    except Exception:
        pass
    cap.release()


class _Brighten:
    """Lifts a dark frame toward a normal level with a gamma curve (one table
    lookup per frame, <1 ms). The gain is smoothed so the picture doesn't pump,
    and frames that are already bright pass through untouched."""
    TARGET, MAX_GAIN = 110.0, 3.5

    def __init__(self):
        self.gain = 1.0
        self._lut = None
        self._lut_gain = None

    def __call__(self, frame):
        import cv2
        import numpy as np
        mean = float(frame[::16, ::16].mean()) + 1.0
        want = max(1.0, min(self.MAX_GAIN, self.TARGET / mean))
        self.gain += (want - self.gain) * 0.1
        if self.gain < 1.05:
            return frame
        g = round(self.gain, 2)
        if g != self._lut_gain:
            # gamma chosen so the frame's mean maps to mean * gain
            m = min(0.95, mean / 255.0)
            gamma = np.log(min(0.95, m * g)) / np.log(m)
            self._lut = (np.linspace(0, 1, 256) ** gamma * 255).clip(0, 255).astype(np.uint8)
            self._lut_gain = g
        return cv2.LUT(frame, self._lut)


def _measure_fps(cap, secs: float = 0.6) -> float:
    for _ in range(3):                    # the first frames are slow to arrive
        cap.read()
    n, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < secs:
        ok, _f = cap.read()
        if not ok:
            return 0.0
        n += 1
    return n / (time.monotonic() - t0)


# The mode chosen by the first probe, reused on every later open (resume after
# a pause, recovery after a dropped camera, the next launch) so the light
# doesn't strobe for ~15 s while modes are re-tested. Delete the file to re-probe.
MODE_PATH = _BASE_DIR / "memory" / "hands" / "camera_mode.json"
# {"mode": (w, h), "fps": measured, "plain": bool}
_chosen: dict | None = None


def _remember_mode(idx: int, mode: tuple[int, int], fps: float, plain: bool) -> None:
    global _chosen
    _chosen = {"mode": tuple(mode), "fps": round(fps, 1), "plain": plain}
    try:
        MODE_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODE_PATH.write_text(json.dumps({"camera_index": idx, "mode": list(mode),
                                         "fps": round(fps, 1), "plain": plain,
                                         "v": _MODE_VERSION}),
                             encoding="utf-8")
    except Exception:
        pass


def _open_camera():
    global _chosen
    import cv2
    idx = 0
    try:
        cfg = json.loads((_BASE_DIR / "config" / "api_keys.json").read_text(encoding="utf-8"))
        idx = int(cfg.get("camera_index", 0))
    except Exception:
        pass
    if _chosen is None:
        try:
            saved = json.loads(MODE_PATH.read_text(encoding="utf-8"))
            # A file from an older probe (e.g. the low-res one) is probed again.
            if (saved.get("camera_index") == idx and "plain" in saved
                    and saved.get("v") == _MODE_VERSION):
                _chosen = {"mode": tuple(saved["mode"]), "fps": saved.get("fps", 0.0),
                           "plain": bool(saved["plain"])}
        except Exception:
            pass
    if _chosen is not None:
        cap = _open_mode(idx, *_chosen["mode"], plain=_chosen["plain"])
        if cap is not None:
            return cap
        _chosen = None                # camera changed or unplugged: probe again
    # Only one capture may be open at a time: with DirectShow, opening the
    # device again silently breaks the earlier capture, so keeping the best
    # one open while probing the next left a capture that never delivers.
    best_mode, best_fps = None, 0.0
    tried = set()
    for w, h in _CAM_MODES:
        cap = _open_mode(idx, w, h)
        if cap is None:
            break
        # A size the camera doesn't have is silently swapped for one it does;
        # skip it rather than probe the same real mode twice.
        real = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if real != (w, h) or real in tried:
            _release(cap)
            continue
        tried.add(real)
        fps = _measure_fps(cap)
        if fps >= _MIN_FPS:
            _remember_mode(idx, (w, h), fps, plain=False)
            return cap
        _release(cap)
        if fps > best_fps + 1.0:          # a lower resolution must actually be faster
            best_mode, best_fps = (w, h), fps
    if best_mode is None:
        return None
    # No 60 fps here, so MJPG and the frame-rate request may buy nothing — and
    # each costs ~0.8 s every time the camera opens. If the camera is as fast
    # without them, open it that way from now on.
    cap = _open_mode(idx, *best_mode, plain=True)
    if cap is not None:
        fps = _measure_fps(cap)
        if fps >= best_fps - 3.0:
            _remember_mode(idx, best_mode, fps, plain=True)
            return cap
        _release(cap)
    _remember_mode(idx, best_mode, best_fps, plain=False)
    return _open_mode(idx, *best_mode)


def _worker(shm_name: str, start_paused: bool) -> None:
    """Camera + landmarker loop. Commands arrive on stdin (P pause, R resume,
    Q quit; EOF — the app went away — also quits); results go to stdout as
    one JSON line per processed frame, and a {"paused": true} heartbeat once a
    second while paused so the app can tell a lost command from a quiet one."""
    import numpy as np
    from multiprocessing import shared_memory

    def emit(obj) -> bool:
        try:
            sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
            sys.stdout.flush()
            return True
        except Exception:
            return False

    def warm(lm) -> None:
        # The first detection builds MediaPipe's graph (a few hundred ms). Do it
        # on a blank frame, so the first real frame is tracked at full speed.
        try:
            lm.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=np.zeros((480, 640, 3), np.uint8)), 0)
        except Exception:
            pass

    try:
        import cv2
        import mediapipe as mp
        landmarker = _make_landmarker()
        shm = shared_memory.SharedMemory(name=shm_name)
    except Exception as e:
        emit({"err": f"hand tracking unavailable: {e}"})
        return
    warm(landmarker)

    quit_ev = threading.Event()
    paused = threading.Event()
    if start_paused:
        paused.set()

    def commands():
        for line in sys.stdin:
            c = line.strip()
            if c == "P":
                paused.set()
            elif c == "R":
                paused.clear()
            elif c == "Q":
                break
        quit_ev.set()

    threading.Thread(target=commands, daemon=True).start()

    # The camera is read on its own thread, which always keeps just the
    # newest frame. Inference takes whatever is newest when it is ready, so
    # a slow detection drops frames instead of falling further behind.
    cond = threading.Condition()
    slot = {"frame": None, "seq": 0, "dead": False}
    cap = None
    reader = None
    reader_stop = threading.Event()

    def read_frames(c, stop):
        while not stop.is_set():
            ok, f = c.read()
            # A reader left over from a camera that has since been reopened
            # must not touch the slot: it used to mark the NEW camera dead.
            if stop.is_set():
                return
            with cond:
                if not ok or f is None:
                    slot["dead"] = True
                    cond.notify_all()
                    return
                slot["frame"] = f
                slot["seq"] += 1
                cond.notify_all()

    def close_camera():
        nonlocal cap, reader
        reader_stop.set()
        if reader is not None:
            reader.join(timeout=1.0)
            reader = None
        if cap is not None:
            _release(cap)
            cap = None

    frames = np.ndarray((_SLOTS * _SLOT_BYTES,), np.uint8, shm.buf)
    t0 = time.monotonic()
    last_ts = 0          # the warm-up detection used timestamp 0
    last_seq = 0
    out_i = 0
    fps, fps_t, fps_n = 0.0, time.monotonic(), 0
    brighten = _Brighten()
    beat_t = 0.0
    opened_t = last_fresh = 0.0
    quick_fails = 0
    exposure, exp_t, manual_exp = _EXPOSURE, 0.0, False
    try:
        while not quit_ev.is_set():
            if paused.is_set():
                close_camera()
                if time.monotonic() - beat_t >= 1.0:
                    beat_t = time.monotonic()
                    if not emit({"paused": True}):
                        break
                time.sleep(0.1)
                continue

            if cap is None:
                cap = _open_camera()
                if cap is None:
                    emit({"err": "camera could not be opened — is another app using it?"})
                    quit_ev.wait(3.0)
                    continue
                with cond:
                    slot.update(frame=None, dead=False)
                reader_stop = threading.Event()
                reader = threading.Thread(target=read_frames,
                                          args=(cap, reader_stop), daemon=True)
                reader.start()
                opened_t = last_fresh = time.monotonic()
                manual_exp = cap.getBackendName() == "DSHOW"
                exposure = _EXPOSURE

            with cond:
                cond.wait_for(lambda: slot["seq"] != last_seq or slot["dead"],
                              timeout=0.5)
                dead = slot["dead"]
                frame = slot["frame"]
                fresh = slot["seq"] != last_seq
                last_seq = slot["seq"]
            if dead:
                close_camera()
                # Dying straight after opening, again and again, is a camera
                # held by another app: say so and back off instead of
                # reopening silently in a tight loop.
                quick_fails = quick_fails + 1 if time.monotonic() - opened_t < 3.0 else 0
                if quick_fails >= 3:
                    emit({"err": "camera is not sending frames — is another app using it?"})
                    quit_ev.wait(3.0)
                else:
                    time.sleep(0.5)
                continue
            if frame is None or not fresh:
                # A driver that stops delivering without reporting an error
                # used to leave tracking frozen for good. Reopen it.
                if time.monotonic() - last_fresh > 2.5:
                    emit({"err": "camera stalled — reopening"})
                    close_camera()
                continue
            last_fresh = time.monotonic()
            quick_fails = 0

            # Fixed exposure keeps the frame rate up in a dim room, but in a
            # bright one it washes the hand out and detection fails. Step it
            # down while the picture is blown out, back up when it is dark.
            if manual_exp and last_fresh - exp_t > 0.7:
                exp_t = last_fresh
                mean = float(frame[::16, ::16].mean())
                step = -1 if mean > 185 and exposure > -11 else (
                       1 if mean < 70 and exposure < _EXPOSURE else 0)
                if step:
                    exposure += step
                    try:
                        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
                    except Exception:
                        pass
            frame = brighten(frame)

            # Hand the frame to the app for core.camera.
            h, w = frame.shape[:2]
            k = out_i % _SLOTS
            out_i += 1
            n = h * w * 3
            if n <= _SLOT_BYTES:
                frames[k * _SLOT_BYTES:k * _SLOT_BYTES + n] = frame.reshape(-1)

            small = frame
            if w > 640:
                small = cv2.resize(frame, (640, int(h * 640 / w)),
                                   interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            ts = int((time.monotonic() - t0) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts
            try:
                res = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            except Exception as e:
                # One bad frame used to end the worker. Start a fresh
                # landmarker (its timestamps restart) and carry on.
                emit({"err": f"tracking error, recovering: {str(e)[:120]}"})
                try:
                    landmarker.close()
                except Exception:
                    pass
                landmarker = _make_landmarker()
                warm(landmarker)
                t0, last_ts = time.monotonic(), 0
                continue
            hands, pinch = [], []
            world = res.hand_world_landmarks or []
            for i, lms in enumerate(res.hand_landmarks or []):
                flat = []
                for p in lms:
                    # Mirror x so moving your hand right moves it right on screen.
                    flat.append(round(1.0 - p.x, 5))
                    flat.append(round(p.y, 5))
                hands.append(flat)
                if i < len(world):
                    a, b = world[i][THUMB_TIP], world[i][INDEX_TIP]
                    pinch.append(round(((a.x - b.x) ** 2 + (a.y - b.y) ** 2
                                        + (a.z - b.z) ** 2) ** 0.5, 4))
                else:
                    pinch.append(None)
            fps_n += 1
            if time.monotonic() - fps_t >= 1.0:
                fps = round(fps_n / (time.monotonic() - fps_t), 1)
                fps_t, fps_n = time.monotonic(), 0
            if not emit({"k": k, "h": h, "w": w, "hands": hands, "pinch": pinch,
                         "fps": fps}):
                break
    finally:
        close_camera()
        try:
            landmarker.close()
        except Exception:
            pass
        del frames
        shm.close()


_tracker: HandTracker | None = None


def tracker() -> HandTracker:
    global _tracker
    if _tracker is None:
        _tracker = HandTracker()
    return _tracker


def is_streaming() -> bool:
    """True while the tracker holds the camera and publishes frames."""
    return _tracker is not None and _tracker.running and not _tracker._paused


if __name__ == "__main__" and len(sys.argv) >= 3 and sys.argv[1] == "--worker":
    _worker(sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == "1")
