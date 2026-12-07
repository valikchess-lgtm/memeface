"""Ядро: пошук облич, згладжування, накладання стікерів, кодування відео зі звуком."""
import math
import os
import random
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, replace

import cv2
import numpy as np

from generator import Item

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODES = ("auto", "face", "eyes", "nose", "head")


def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def data_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    p = os.path.join(base, "MemeFace")
    os.makedirs(p, exist_ok=True)
    return p


# ------------------------------------------------------------------ ffmpeg
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise RuntimeError("Не знайдено ffmpeg. Встановіть пакет imageio-ffmpeg (pip install imageio-ffmpeg).")


def _no_window():
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ------------------------------------------------------------------ дані про обличчя
@dataclass
class Face:
    cx: float; cy: float          # центр рамки обличчя
    fw: float; fh: float          # ширина/висота обличчя
    angle: float                  # нахил голови (градуси, за годинниковою стрілкою)
    eyes: tuple                   # центр між очима
    eye_dist: float
    top: tuple                    # верх чола
    nose: tuple


def face_from_landmarks(pts):
    """pts: масив (N,2) у пікселях."""
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    r_eye, l_eye = pts[33], pts[263]          # зовнішні кутики очей
    ang = math.degrees(math.atan2(l_eye[1] - r_eye[1], l_eye[0] - r_eye[0]))
    eyes = (pts[[33, 133, 362, 263]].mean(axis=0))
    return Face((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, ang,
                (float(eyes[0]), float(eyes[1])), float(np.linalg.norm(l_eye - r_eye)),
                (float(pts[10][0]), float(pts[10][1])), (float(pts[1][0]), float(pts[1][1])))


# ------------------------------------------------------------------ детектор (MediaPipe)
def ensure_model():
    local = os.path.join(app_dir(), "face_landmarker.task")
    if os.path.isfile(local):
        return local
    path = os.path.join(data_dir(), "face_landmarker.task")
    if not os.path.isfile(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, path)
    return path


class MediaPipeDetector:
    def __init__(self, max_faces=3):
        import mediapipe as mp
        self.mp = mp
        with open(ensure_model(), "rb") as f:     # буфер, а не шлях: кирилиця в шляху ламає MediaPipe
            buf = f.read()
        v = mp.tasks.vision

        def make(mode):
            return v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=buf),
                running_mode=mode, num_faces=max_faces,
                min_face_detection_confidence=0.4, min_face_presence_confidence=0.4,
                min_tracking_confidence=0.4))
        self._make = make
        self._modes = v.RunningMode if hasattr(v, "RunningMode") else v.VisionTaskRunningMode
        self._video = None
        self._image = None

    def detect(self, frame_bgr, ts_ms=None):
        """ts_ms=None -> окреме фото (прев'ю); інакше — відео (потрібен зростаючий час)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if ts_ms is None:
            if self._image is None:
                self._image = self._make(self._modes.IMAGE)
            res = self._image.detect(img)
        else:
            if self._video is None:
                self._video = self._make(self._modes.VIDEO)
            res = self._video.detect_for_video(img, int(ts_ms))
        faces = []
        for lm in res.face_landmarks:
            pts = np.array([(p.x * w, p.y * h) for p in lm[:468]], dtype=np.float32)
            faces.append(face_from_landmarks(pts))
        return faces

    def close(self):
        for d in (self._video, self._image):
            if d is not None:
                d.close()


# ------------------------------------------------------------------ стікери
def load_sticker(path):
    data = np.fromfile(path, dtype=np.uint8)        # працює і з кирилицею у шляху
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Не вдалося прочитати зображення: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def mode_for(path, mode="auto"):
    if mode != "auto":
        return mode
    name = os.path.basename(path).lower()
    for m in ("eyes", "nose", "head", "face"):
        if name.startswith(m):
            return m
    return "face"


def item_from_file(path, mode="auto"):
    img = load_sticker(path)
    return Item(img, mode_for(path, mode), name=os.path.basename(path))


def placement(face, item, scale):
    """-> (x, y, ширина_стікера, кут)."""
    mode, aspect = item.mode, item.aspect
    s = scale * item.mult
    a = math.radians(face.angle)
    down = (-math.sin(a), math.cos(a))
    up = (-down[0], -down[1])
    if mode == "eyes":
        x, y, w = face.eyes[0], face.eyes[1], face.eye_dist * 2.2 * s
    elif mode == "nose":
        x, y, w = face.nose[0], face.nose[1], face.fw * 0.32 * s
    elif mode == "head":
        w = face.fw * 1.25 * s
        off = w * aspect / 2 - 0.08 * face.fh
        x, y = face.top[0] + up[0] * off, face.top[1] + up[1] * off
    else:
        x, y = face.cx, face.cy
        w = max(face.fw, face.fh / max(aspect, 0.01)) * 1.12 * s
    x += down[0] * item.dy * face.fh
    y += down[1] * item.dy * face.fh
    return x, y, w, face.angle


def overlay(frame, sticker, cx, cy, width, angle):
    """Альфа-накладання зі зміною розміру та поворотом навколо центру стікера."""
    if width < 4:
        return
    sh0, sw0 = sticker.shape[:2]
    k = width / sw0
    nw, nh = max(2, int(round(sw0 * k))), max(2, int(round(sh0 * k)))
    st = cv2.resize(sticker, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    if abs(angle) > 0.5:
        M = cv2.getRotationMatrix2D((nw / 2, nh / 2), -angle, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        bw, bh = int(nh * sin + nw * cos), int(nh * cos + nw * sin)
        M[0, 2] += bw / 2 - nw / 2
        M[1, 2] += bh / 2 - nh / 2
        st = cv2.warpAffine(st, M, (bw, bh), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    h, w = st.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + w, frame.shape[1]), min(y0 + h, frame.shape[0])
    if fx1 <= fx0 or fy1 <= fy0:
        return
    s = st[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    a = (s[:, :, 3:4].astype(np.float32)) / 255.0
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (s[:, :, :3] * a + roi * (1 - a)).astype(np.uint8)


# ------------------------------------------------------------------ згладжування й зміна мемів
class Track:
    def __init__(self, face):
        self.fc = (face.cx, face.cy)
        self.fw = face.fw
        self.p = None                 # x, y, w, angle (згладжені)
        self.miss = 0
        self.item = None
        self.age = 0

    def update(self, p, alpha):
        p = np.array(p, dtype=np.float64)
        if self.p is None:
            self.p = p
            return
        d = (p[3] - self.p[3] + 180) % 360 - 180   # найкоротша дуга для кута
        p[3] = self.p[3] + d
        self.p = alpha * self.p + (1 - alpha) * p


def pop_factor(age):
    """Пружинна поява: 0 -> з перельотом -> 1."""
    return max(0.0, 1 - math.exp(-age / 2.5) * math.cos(age * 0.9))


class Renderer:
    """provider() -> Item. Кожне обличчя може мати свій мем; мем може змінюватись кожні interval кадрів."""

    def __init__(self, provider, scale=1.0, smooth=0.5, hold=6, interval=0, per_face=True,
                 mode_override="auto", pop=True):
        self.provider, self.scale = provider, scale
        self.smooth = min(max(smooth, 0.0), 0.95)
        self.hold, self.interval, self.per_face = hold, interval, per_face
        self.mode_override, self.pop = mode_override, pop
        self.tracks, self.shared = [], None
        self.next_switch = interval

    def _new_item(self):
        if self.per_face:
            it = self.provider()
        else:
            if self.shared is None:
                self.shared = self.provider()
            it = self.shared
        if self.mode_override != "auto":
            it = replace(it, mode=self.mode_override)
        return it

    def process(self, frame, faces, idx=0):
        if self.interval and idx >= self.next_switch:
            self.shared = None
            for t in self.tracks:
                t.item = None
            self.next_switch = idx + self.interval
        used = set()
        for f in faces:
            best, bd = None, 1e18
            for i, t in enumerate(self.tracks):
                if i in used:
                    continue
                d = math.hypot(t.fc[0] - f.cx, t.fc[1] - f.cy)
                if d < bd and d < max(t.fw, f.fw) * 1.2:
                    best, bd = i, d
            if best is None:
                self.tracks.append(Track(f)); best = len(self.tracks) - 1
            used.add(best)
            t = self.tracks[best]
            t.fc, t.fw, t.miss = (f.cx, f.cy), f.fw, 0
            changed = t.item is None
            if changed:
                t.item, t.age = self._new_item(), 0
            raw = placement(f, t.item, self.scale)
            if changed:
                t.p = None
            t.update(raw, self.smooth)
        for i, t in enumerate(self.tracks):
            if i not in used:
                t.miss += 1
        self.tracks = [t for t in self.tracks if t.miss <= self.hold]
        for t in self.tracks:
            if t.item is None or t.p is None:
                continue
            k = pop_factor(t.age) if self.pop else 1.0
            t.age += 1
            overlay(frame, t.item.img, t.p[0], t.p[1], t.p[2] * k, t.p[3])
        return frame


def make_provider(groups, files=(), seed=None):
    """groups: id груп генератора (і 'mine' для власних PNG зі списку files)."""
    import generator
    rng = random.Random(seed)
    cache = {}
    gens = [g for g in groups if g in generator.GROUPS]
    use_files = "mine" in groups and files

    def provider():
        pool = gens + (["mine"] if use_files else [])
        if not pool:
            raise ValueError("Не вибрано жодної групи мемів.")
        g = rng.choice(pool)
        if g == "mine":
            p = rng.choice(list(files))
            if p not in cache:
                cache[p] = item_from_file(p)
            return cache[p]
        return generator.generate(g, rng)
    return provider


def fixed_provider(item):
    return lambda: item


# ------------------------------------------------------------------ обробка відео
def process_video(src, dst, provider, detector, scale=1.0, smooth=0.5, interval_s=0.0, per_face=True,
                  mode_override="auto", on_progress=None, should_cancel=None, crf=18):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("Не вдалося відкрити відео.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Відео порожнє.")
    h, w = frame.shape[:2]
    w2, h2 = w - w % 2, h - h % 2            # H.264 любить парні розміри
    rend = Renderer(provider, scale, smooth, interval=int(interval_s * fps), per_face=per_face,
                    mode_override=mode_override)
    cmd = [ffmpeg_exe(), "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w2}x{h2}", "-r", f"{fps:.5f}", "-i", "-",
           "-i", src, "-map", "0:v:0", "-map", "1:a:0?",
           "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", dst]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_no_window())
    i = 0
    try:
        while ok:
            if should_cancel and should_cancel():
                raise InterruptedError("Скасовано")
            faces = detector.detect(frame, ts_ms=i * 1000.0 / fps)
            frame = rend.process(frame, faces, i)
            proc.stdin.write(np.ascontiguousarray(frame[:h2, :w2]).tobytes())
            i += 1
            if on_progress:
                on_progress(i, total)
            ok, frame = cap.read()
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg: " + err[-500:])
    except BaseException:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.kill()
        if os.path.exists(dst):
            try: os.remove(dst)
            except OSError: pass
        raise
    finally:
        cap.release()
    return i


def read_frame(src, index):
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def preview_frame(frame, item, detector, scale=1.0, mode_override="auto"):
    """Накладає один мем на кадр (без пружної появи)."""
    rend = Renderer(fixed_provider(item), scale, 0.0, mode_override=mode_override, pop=False)
    return rend.process(frame.copy(), detector.detect(frame), 0)
