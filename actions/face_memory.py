"""
face_memory — JARVIS remembers faces.

Register a person once through the webcam ("this is Alex, remember him") and
JARVIS recognises them from then on: when asked "who is this?", and every time
the camera is used for vision, where the names of recognised people are handed
to the model alongside the image.

How it works
    Detection   OpenCV YuNet   (cv2.FaceDetectorYN,  ~0.2 MB model)
    Identity    OpenCV SFace   (cv2.FaceRecognizerSF, ~37 MB model)
Both ship inside opencv-python itself — no dlib, no compiler, no GPU. The two
ONNX model files are downloaded once, on first use, into memory/faces/models.

Storage (all local, never uploaded)
    memory/faces/faces.json     name → embeddings, notes, first/last seen
    memory/faces/photos/*.jpg   one reference crop per person
Each registration also writes a line into long-term memory (category 'faces'),
so the assistant knows who it can recognise without having to look.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import cv2
    _CV2 = hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")
except ImportError:                                   # pragma: no cover
    cv2 = None
    _CV2 = False


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


FACES_DIR  = _base_dir() / "memory" / "faces"
MODELS_DIR = FACES_DIR / "models"
PHOTOS_DIR = FACES_DIR / "photos"
DB_PATH    = FACES_DIR / "faces.json"

_MODELS = {
    "detector": ("face_detection_yunet_2023mar.onnx",
                 "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                 100_000),
    "recognizer": ("face_recognition_sface_2021dec.onnx",
                   "models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
                   10_000_000),
}
_MIRRORS = (
    "https://github.com/opencv/opencv_zoo/raw/main/{}",
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/{}",
)

# SFace cosine similarity. OpenCV's published threshold is 0.363; a little
# stricter here because a wrong name is worse than "someone I don't know".
MATCH_THRESHOLD   = 0.40
MAX_EMBEDDINGS    = 25          # per person — more angles, better recall
REGISTER_SAMPLES  = 8
REGISTER_SECONDS  = 6.0         # keep sampling this long to collect them
_MIN_FACE_PX      = 40
# YuNet confidence. Recognition and vision tagging stay strict; registration
# accepts weaker detections because the hand tracker's frames (fixed exposure,
# gamma-lifted) score lower, and the name is given, not guessed.
DETECT_SCORE      = 0.85
REGISTER_SCORE    = 0.6

_lock = threading.RLock()
_detector = None
_recognizer = None


# ── Models ───────────────────────────────────────────────────────────────────

def _download(rel: str, dest: Path, min_size: int) -> None:
    import requests
    last = None
    for tpl in _MIRRORS:
        url = tpl.format(rel)
        try:
            r = requests.get(url, timeout=60, allow_redirects=True)
            r.raise_for_status()
            data = r.content
            if len(data) < min_size or data[:40].startswith(b"version https://git-lfs"):
                raise RuntimeError(f"got {len(data)} bytes, not the model")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            print(f"[Faces] ⬇ {dest.name} ({len(data) / 1e6:.1f} MB)")
            return
        except Exception as e:
            last = e
            print(f"[Faces] download failed from {url}: {e}")
    raise RuntimeError(f"Could not download {dest.name}: {last}")


def _ensure_models() -> None:
    global _detector, _recognizer
    if not _CV2:
        raise RuntimeError("OpenCV with FaceDetectorYN is required: pip install -U opencv-python")
    with _lock:
        if _detector is not None and _recognizer is not None:
            return
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        paths = {}
        for key, (fname, rel, min_size) in _MODELS.items():
            p = MODELS_DIR / fname
            if not p.exists() or p.stat().st_size < min_size:
                _download(rel, p, min_size)
            paths[key] = str(p)
        _detector = cv2.FaceDetectorYN.create(paths["detector"], "", (320, 320), REGISTER_SCORE, 0.3, 5000)
        _recognizer = cv2.FaceRecognizerSF.create(paths["recognizer"], "")


# ── Database ─────────────────────────────────────────────────────────────────

def _load_db() -> dict:
    try:
        data = json.loads(DB_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("people"), dict):
            return data
    except Exception:
        pass
    return {"people": {}}


def _save_db(db: dict) -> None:
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DB_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(db, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(DB_PATH)


def _key(name: str) -> str:
    return re.sub(r"[^\w]+", "_", (name or "").strip().lower()).strip("_")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _sync_long_term(person: dict | None, key: str) -> None:
    """Mirror the person into long-term memory so the model knows who it can
    recognise without calling a tool."""
    try:
        from memory.memory_manager import forget, remember
        if person is None:
            forget(key, "faces")
            return
        desc = f"{person['name']} — face registered {person.get('registered', '')[:10]}"
        if person.get("notes"):
            desc += f"; {person['notes']}"
        remember(key, desc, "faces")
    except Exception as e:
        print(f"[Faces] long-term memory sync failed: {e}")


# ── Vision core ──────────────────────────────────────────────────────────────

def _detect(frame, min_score: float = DETECT_SCORE) -> list:
    h, w = frame.shape[:2]
    with _lock:
        _detector.setInputSize((w, h))
        _ok, faces = _detector.detect(frame)
    if faces is None:
        return []
    faces = [f for f in faces
             if f[2] >= _MIN_FACE_PX and f[3] >= _MIN_FACE_PX and f[-1] >= min_score]
    faces.sort(key=lambda f: f[2] * f[3], reverse=True)
    return faces


def _embed(frame, face) -> np.ndarray:
    with _lock:
        aligned = _recognizer.alignCrop(frame, face)
        feat = _recognizer.feature(aligned)
    v = feat.flatten().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def _match(vec: np.ndarray, db: dict) -> tuple[str | None, float]:
    best_key, best = None, -1.0
    for key, person in db["people"].items():
        embs = np.asarray(person.get("embeddings") or [], dtype=np.float32)
        if embs.size == 0:
            continue
        score = float(np.max(embs @ vec))
        if score > best:
            best_key, best = key, score
    if best_key is not None and best >= MATCH_THRESHOLD:
        return best_key, best
    return None, best


def _position(face, width: int) -> str:
    cx = face[0] + face[2] / 2
    if cx < width / 3:
        return "left of frame"
    if cx > 2 * width / 3:
        return "right of frame"
    return "centre of frame"


def _crop(frame, face):
    x, y, w, h = (int(v) for v in face[:4])
    pad = int(0.25 * max(w, h))
    H, W = frame.shape[:2]
    return frame[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)]


def identify_frame(frame, update_seen: bool = True) -> list[dict]:
    """[{name|None, score, where}] for every face in a BGR frame."""
    _ensure_models()
    faces = _detect(frame)
    if not faces:
        return []
    db = _load_db()
    out, seen = [], False
    for f in faces:
        vec = _embed(frame, f)
        key, score = _match(vec, db)
        name = db["people"][key]["name"] if key else None
        out.append({"key": key, "name": name, "score": round(score, 3),
                    "where": _position(f, frame.shape[1])})
        if key and update_seen:
            p = db["people"][key]
            p["last_seen"] = _now()
            p["times_seen"] = int(p.get("times_seen", 0)) + 1
            seen = True
    if seen:
        with _lock:
            _save_db(db)
    return out


def describe_jpeg(img_bytes: bytes) -> str:
    """Used by the vision path: a one-line tag naming the people in a webcam
    frame, or '' when no face is visible or recognition is unavailable."""
    try:
        if not _CV2 or not img_bytes:
            return ""
        if not (MODELS_DIR.exists() and DB_PATH.exists()):
            return ""                        # nobody registered yet — stay cheap
        frame = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return ""
        res = identify_frame(frame)
        if not res:
            return ""
        parts = [f"{r['name']} ({r['where']})" if r["name"]
                 else f"an unregistered person ({r['where']})" for r in res]
        return "[FACES RECOGNISED: " + "; ".join(parts) + "]"
    except Exception as e:
        print(f"[Faces] describe failed: {e}")
        return ""


# ── Actions ──────────────────────────────────────────────────────────────────

def _register(name: str, notes: str, stream_started: bool = False) -> str:
    from core.camera import grab_frames
    name = (name or "").strip()
    if not name:
        return "I need the person's name to register their face."
    key = _key(name)
    _ensure_models()

    # Sample until enough frames had a face or time runs out: the stream's
    # exposure is often still settling when registration starts.
    embs, best_crop, best_area, multi = [], None, 0, False
    wait = 4.0 if stream_started else 0.0
    deadline = time.monotonic() + REGISTER_SECONDS + wait
    while len(embs) < REGISTER_SAMPLES and time.monotonic() < deadline:
        frames = grab_frames(REGISTER_SAMPLES - len(embs), interval=0.18,
                             wait_stream=wait)
        wait = 0.0
        for fr in frames:
            faces = _detect(fr, REGISTER_SCORE)
            if not faces:
                continue
            if len(faces) > 1:
                multi = True
            f = faces[0]                     # largest = nearest to the camera
            embs.append(_embed(fr, f))
            area = f[2] * f[3]
            if area > best_area:
                best_area, best_crop = area, _crop(fr, f)

    if len(embs) < 2:
        return ("I could not see a face clearly enough to register. Ask them to "
                "face the camera in good light, then try again.")

    db = _load_db()
    mean = np.mean(embs, axis=0)
    mean /= np.linalg.norm(mean) + 1e-9
    other, score = _match(mean, {"people": {k: v for k, v in db["people"].items() if k != key}})
    warn = ""
    if other:
        warn = (f" Note: this face also looks like {db['people'][other]['name']} "
                f"(similarity {score:.2f}).")

    person = db["people"].get(key) or {"name": name, "registered": _now(),
                                        "embeddings": [], "times_seen": 0}
    person["name"] = name
    if notes:
        person["notes"] = notes.strip()
    person["embeddings"] = (person["embeddings"] + [e.tolist() for e in embs])[-MAX_EMBEDDINGS:]
    person["last_seen"] = _now()
    if best_crop is not None and best_crop.size:
        PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", best_crop)   # imwrite chokes on non-ASCII paths
        if ok:
            (PHOTOS_DIR / f"{key}.jpg").write_bytes(buf.tobytes())
            person["photo"] = f"{key}.jpg"
    existed = key in db["people"]
    db["people"][key] = person
    with _lock:
        _save_db(db)
    _sync_long_term(person, key)

    verb = "Updated" if existed else "Registered"
    extra = (" More than one face was in view — I used the one nearest the camera."
             if multi else "")
    return (f"{verb} {name}'s face from {len(embs)} samples "
            f"({len(person['embeddings'])} stored). I will recognise them from now on."
            f"{extra}{warn}")


def _identify() -> str:
    from core.camera import grab_frames
    _ensure_models()
    frames = grab_frames(3, interval=0.2)
    best = []
    for fr in frames:
        res = identify_frame(fr, update_seen=False)
        if len([r for r in res if r["name"]]) > len([r for r in best if r["name"]]) or \
                (not best and res):
            best = res
    if not best:
        return "No face is visible to the camera right now."
    db = _load_db()
    lines = []
    for r in best:
        if r["name"]:
            p = db["people"].get(r["key"], {})
            p["last_seen"] = _now()
            p["times_seen"] = int(p.get("times_seen", 0)) + 1
            note = f" — {p['notes']}" if p.get("notes") else ""
            lines.append(f"{r['name']} ({r['where']}, match {r['score']:.2f}){note}")
        else:
            lines.append(f"Unknown person ({r['where']}) — not registered. "
                         f"Offer to register them if the user tells you who it is.")
    with _lock:
        _save_db(db)
    return "People in view:\n" + "\n".join(lines)


def _list() -> str:
    people = _load_db()["people"]
    if not people:
        return "No faces are registered yet."
    rows = []
    for p in sorted(people.values(), key=lambda p: p["name"].lower()):
        rows.append(f"{p['name']} — registered {p.get('registered', '?')[:10]}, "
                    f"last seen {p.get('last_seen', 'never')}, "
                    f"seen {p.get('times_seen', 0)}x"
                    + (f"; {p['notes']}" if p.get("notes") else ""))
    return f"{len(rows)} registered face(s):\n" + "\n".join(rows)


def _forget(name: str) -> str:
    key = _key(name)
    db = _load_db()
    if key not in db["people"]:
        matches = [k for k, p in db["people"].items() if _key(name) in k]
        if len(matches) != 1:
            return f"No registered face named '{name}'."
        key = matches[0]
    person = db["people"].pop(key)
    with _lock:
        _save_db(db)
    try:
        if person.get("photo"):
            (PHOTOS_DIR / person["photo"]).unlink()
    except Exception:
        pass
    _sync_long_term(None, key)
    return f"Forgot {person['name']}'s face."


def _rename(name: str, new_name: str) -> str:
    key, new_key = _key(name), _key(new_name)
    if not new_key:
        return "Give me the new name."
    db = _load_db()
    if key not in db["people"]:
        return f"No registered face named '{name}'."
    person = db["people"].pop(key)
    person["name"] = new_name.strip()
    db["people"][new_key] = person
    with _lock:
        _save_db(db)
    _sync_long_term(None, key)
    _sync_long_term(person, new_key)
    return f"Renamed {name} to {new_name}."


def _update_notes(name: str, notes: str) -> str:
    key = _key(name)
    db = _load_db()
    if key not in db["people"]:
        return f"No registered face named '{name}'."
    db["people"][key]["notes"] = notes.strip()
    with _lock:
        _save_db(db)
    _sync_long_term(db["people"][key], key)
    return f"Updated notes for {db['people'][key]['name']}."


def face_memory(parameters: dict, player=None) -> str:
    action = str(parameters.get("action", "identify") or "identify").lower().strip()
    name   = str(parameters.get("name", "") or "")
    notes  = str(parameters.get("notes", "") or "")
    try:
        if action in ("register", "add", "remember", "learn", "update"):
            # Show the live feed so the person can see they are in frame; the
            # samples are then read from that stream rather than competing
            # with it for the device.
            from core.camera import latest
            started = False
            if player is not None and latest() is None:
                try:
                    _ensure_models()          # download first, so the feed isn't up for nothing
                    player.start_camera_stream()
                    started = True
                except Exception:
                    pass
            try:
                return _register(name, notes, stream_started=started)
            finally:
                if started:
                    try:
                        player.stop_camera_stream()
                    except Exception:
                        pass
        if action in ("identify", "who", "recognize", "recognise"):
            return _identify()
        if action == "list":
            return _list()
        if action in ("forget", "delete", "remove"):
            return _forget(name)
        if action == "rename":
            return _rename(name, str(parameters.get("new_name", "") or ""))
        if action == "notes":
            return _update_notes(name, notes)
        return f"Unknown action '{action}'. Use register | identify | list | forget | rename | notes."
    except Exception as e:
        return f"Face memory error: {e}"


TOOL = {
    "name": "face_memory",
    "description": (
        "Recognise and remember people's faces through the webcam, permanently. "
        "register — when the user introduces someone or themselves on camera "
        "('this is Alex', 'remember my face', 'register me as Sam'): captures "
        "several frames and stores the face under that name; call again with the "
        "same name to add more angles. "
        "identify — 'who is this', 'who am I', 'do you know this person', "
        "'who's in front of the camera'. "
        "list — who can you recognise. forget — delete a person's face. "
        "rename — fix a name (needs new_name). notes — attach details to a person. "
        "Webcam vision frames are also tagged with recognised names automatically."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action":   {"type": "STRING", "description": "register | identify | list | forget | rename | notes"},
            "name":     {"type": "STRING", "description": "The person's name (register / forget / rename / notes)"},
            "notes":    {"type": "STRING", "description": "Optional details about the person, e.g. 'user's brother, likes chess'"},
            "new_name": {"type": "STRING", "description": "New name, for rename"},
        },
        "required": ["action"],
    },
    "handler": face_memory,
}
