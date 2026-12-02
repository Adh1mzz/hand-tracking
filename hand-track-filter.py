import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
import numpy as np
import threading
import random
import math
import time
import os
import shutil
import subprocess
import urllib.request
import wave
import pygame

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None


# ==========================================
# 1. KONFIGURASI PATH, PERFORMA & AUDIO
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_FILE = os.path.join(BASE_DIR, "lagu.mp3")  # Pastikan file ini ada di folder yang sama
MODEL_FILE = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# Resolusi kamera standar MJPG 30 FPS & lebar frame untuk deteksi MediaPipe
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
DETECT_MAX_WIDTH = 480

# Pengaturan Auto Record & Stabilitas Gestur
AUTO_RECORD = True
RECORD_FPS = 25.0
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
GESTURE_HOLD_SECONDS = 0.25

# Atur detik mulai (timestamp) untuk masing-masing gestur
AUDIO_TIMESTAMPS = {
    "EXTREME THUNDERSTORM": 0.0,   # Bagian "Kau goreskan luka hati..." (Jempol Bawah)
    "FLYING LOVE": 6.0,            # Bagian "Cinta yang kau beri..." (Bentuk Hati)
    "CYBERPUNK LASER CLUB": 12.0,  # Bagian Beat Drop / "Pergilah cintaku..." (Jari Metal)
}

# Inisialisasi Pygame Mixer secara aman
audio_ready = False
try:
    pygame.mixer.init()
    if os.path.exists(AUDIO_FILE):
        pygame.mixer.music.load(AUDIO_FILE)
        audio_ready = True
    else:
        print(f"[WARNING] File '{AUDIO_FILE}' tidak ditemukan. Filter tetap jalan tanpa suara.")
except pygame.error as exc:
    print(f"[WARNING] Gagal inisialisasi audio ({exc}). Filter tetap jalan tanpa suara.")


def ensure_hand_landmarker_model(model_path):
    """Memastikan file model MediaPipe HandLandmarker tersedia di lokal."""
    if os.path.exists(model_path):
        return model_path
    print("[INFO] Mengunduh model MediaPipe hand_landmarker.task...")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    print(f"[INFO] Model berhasil disimpan ke: {model_path}")
    return model_path


def play_filter_audio(filter_name):
    """Memutar lagu mulai dari timestamp tertentu sesuai filter aktif."""
    if not audio_ready:
        return
    try:
        if filter_name in AUDIO_TIMESTAMPS:
            start_sec = AUDIO_TIMESTAMPS[filter_name]
            pygame.mixer.music.play(loops=-1, start=start_sec)
        else:
            pygame.mixer.music.stop()
    except pygame.error as exc:
        print(f"[WARNING] Gagal memutar audio: {exc}")


# ==========================================
# 2. ASYNC CAMERA & ASYNC HAND TRACKER (HIGH FPS)
# ==========================================
class AsyncCamera:
    def __init__(self, src=0, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS):
        if os.name == "nt":
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(src)
        else:
            self.cap = cv2.VideoCapture(src)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Kamera (index {src}) tidak dapat dibuka. Pastikan webcam terhubung dan tidak sedang digunakan aplikasi lain."
            )

        # MJPG mencegah webcam USB terkunci di mode YUY2 ber-FPS rendah (5-10 FPS)
        mjpg_fourcc = ord("M") | (ord("J") << 8) | (ord("P") << 16) | (ord("G") << 24)
        self.cap.set(cv2.CAP_PROP_FOURCC, mjpg_fourcc)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.cond = threading.Condition()
        self.ret, self.frame = self.cap.read()
        self.frame_id = 1 if (self.ret and self.frame is not None) else 0
        self.running = True
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.cond:
                self.ret = ret
                self.frame = frame
                if ret and frame is not None:
                    self.frame_id += 1
                    self.cond.notify_all()
            if not ret:
                time.sleep(0.005)

    def read(self, last_frame_id=0, timeout=0.05):
        with self.cond:
            if self.frame_id == last_frame_id and self.running:
                self.cond.wait(timeout=timeout)
            if not self.ret or self.frame is None:
                return False, None, self.frame_id
            return True, self.frame.copy(), self.frame_id

    def release(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.cap.release()


class AsyncHandTracker:
    """Menjalankan MediaPipe HandLandmarker di thread terpisah agar render video tetap smooth."""

    def __init__(self, options, detect_max_width=DETECT_MAX_WIDTH):
        self.options = options
        self.detect_max_width = detect_max_width
        self.cond = threading.Condition()
        self.pending_frame: np.ndarray | None = None
        self.latest_landmarks = []
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def submit(self, frame: np.ndarray):
        with self.cond:
            self.pending_frame = frame.copy()
            self.cond.notify()

    def get_latest(self):
        with self.cond:
            return self.latest_landmarks

    def clear_latest(self):
        with self.cond:
            self.latest_landmarks = []
            self.pending_frame = None

    def _worker(self):
        last_timestamp_ms = -1
        with vision.HandLandmarker.create_from_options(self.options) as hands:
            while self.running:
                with self.cond:
                    while self.pending_frame is None and self.running:
                        self.cond.wait(timeout=0.05)
                    if not self.running:
                        break
                    frame = self.pending_frame
                    self.pending_frame = None

                if frame is None:
                    continue

                h, w = frame.shape[:2]
                if w > self.detect_max_width:
                    scale = self.detect_max_width / w
                    det_frame = cv2.resize(
                        frame,
                        (self.detect_max_width, max(1, int(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    det_frame = frame

                rgb = np.ascontiguousarray(cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(last_timestamp_ms + 1, int(time.monotonic() * 1000))
                last_timestamp_ms = timestamp_ms

                results = hands.detect_for_video(mp_image, timestamp_ms)
                landmarks = results.hand_landmarks if results.hand_landmarks else []
                with self.cond:
                    self.latest_landmarks = landmarks

    def release(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


def _get_ffmpeg_exe():
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    return shutil.which("ffmpeg")


def _fill_looped_pcm(dst, out_start, out_end, song_pcm, song_start):
    total_song = len(song_pcm)
    if total_song == 0 or out_end <= out_start:
        return
    src_pos = song_start % total_song
    dst_pos = out_start
    remaining = out_end - out_start
    while remaining > 0:
        chunk = min(remaining, total_song - src_pos)
        dst[dst_pos : dst_pos + chunk] = song_pcm[src_pos : src_pos + chunk]
        dst_pos += chunk
        remaining -= chunk
        src_pos = (src_pos + chunk) % total_song


class AutoRecorder:
    """Merekam output video secara asinkron di background thread dan menyertakan audio lagu.mp3."""

    def __init__(self, output_dir=RECORDINGS_DIR, fps=RECORD_FPS, audio_file=AUDIO_FILE):
        self.output_dir = output_dir
        self.fps = fps
        self.audio_file = audio_file
        self.writer = None
        self.filepath: str | None = None
        self.temp_video_path: str | None = None
        self.recording = False
        self.start_time = 0.0
        self.written_frames = 0
        self.frame_size: tuple[int, int] | None = None
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._thread: threading.Thread | None = None
        self._audio_events: list[tuple[float, str]] = []

    def start(self, frame_shape, initial_filter="NONE"):
        h, w = frame_shape[:2]
        os.makedirs(self.output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(self.output_dir, f"hand_filter_{timestamp}.mp4")
        self.temp_video_path = os.path.join(self.output_dir, f"._tmp_{timestamp}.mp4")
        mp4v_fourcc = ord("m") | (ord("p") << 8) | (ord("4") << 16) | (ord("v") << 24)
        self.writer = cv2.VideoWriter(self.temp_video_path, mp4v_fourcc, self.fps, (w, h))
        if not self.writer.isOpened():
            self.writer.release()
            self.writer = None
            print(f"[WARNING] Gagal memulai rekaman ke {self.filepath}")
            return False

        self.frame_size = (w, h)
        self.start_time = time.perf_counter()
        self.written_frames = 0
        with self._lock:
            self._latest_frame = None
            self._audio_events = [(0.0, initial_filter)]
        self.recording = True
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()
        print(f"[REC] Mulai merekam ke: {self.filepath}")
        return True

    def write(self, frame: np.ndarray):
        if not self.recording:
            return
        with self._lock:
            self._latest_frame = frame.copy()

    def record_audio_event(self, filter_name: str):
        if not self.recording:
            return
        elapsed = max(0.0, time.perf_counter() - self.start_time)
        with self._lock:
            self._audio_events.append((elapsed, filter_name))

    def _writer_loop(self):
        interval = 1.0 / self.fps
        next_tick = self.start_time
        while self.recording:
            now = time.perf_counter()
            sleep_sec = next_tick - now
            if sleep_sec > 0:
                time.sleep(min(sleep_sec, 0.02))
                continue

            with self._lock:
                frame = self._latest_frame

            if frame is not None and self.writer is not None:
                if self.frame_size is not None:
                    h, w = frame.shape[:2]
                    if (w, h) != self.frame_size:
                        frame = cv2.resize(frame, self.frame_size, interpolation=cv2.INTER_LINEAR)
                self.writer.write(frame)
                self.written_frames += 1

            next_tick += interval
            if time.perf_counter() - next_tick > interval * 3:
                next_tick = time.perf_counter()

    def elapsed_seconds(self):
        if not self.recording or self.start_time == 0.0:
            return 0.0
        return time.perf_counter() - self.start_time

    def _mux_audio(self, video_path: str, out_path: str, total_duration: float, events: list[tuple[float, str]]):
        ffmpeg_exe = _get_ffmpeg_exe()
        if not ffmpeg_exe or not os.path.exists(self.audio_file):
            return False

        segments = []
        for idx, (seg_start, filter_name) in enumerate(events):
            seg_end = events[idx + 1][0] if idx + 1 < len(events) else total_duration
            seg_end = min(total_duration, seg_end)
            if filter_name in AUDIO_TIMESTAMPS and (seg_end - seg_start) > 0.05:
                segments.append((max(0.0, seg_start), seg_end, filter_name))

        if not segments:
            return False

        sr = 44100
        total_samples = max(1, int(round(total_duration * sr)))
        proc = subprocess.run(
            [ffmpeg_exe, "-y", "-i", self.audio_file, "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "2", "pipe:1"],
            capture_output=True,
        )
        if proc.returncode != 0 or not proc.stdout:
            return False

        song_pcm = np.frombuffer(proc.stdout, dtype=np.int16).reshape(-1, 2)
        out_pcm = np.zeros((total_samples, 2), dtype=np.int16)
        for seg_start, seg_end, filter_name in segments:
            out_s = int(seg_start * sr)
            out_e = min(total_samples, int(seg_end * sr))
            song_s = int(AUDIO_TIMESTAMPS[filter_name] * sr)
            _fill_looped_pcm(out_pcm, out_s, out_e, song_pcm, song_s)

        wav_path = video_path + ".wav"
        try:
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(out_pcm.tobytes())

            mux = subprocess.run(
                [ffmpeg_exe, "-y", "-i", video_path, "-i", wav_path, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out_path],
                capture_output=True,
            )
            return mux.returncode == 0 and os.path.exists(out_path)
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    def stop(self):
        saved_path = self.filepath
        temp_path = self.temp_video_path
        was_recording = self.recording
        self.recording = False

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

        if self.writer is not None:
            self.writer.release()
            self.writer = None

        written = self.written_frames
        total_duration = written / self.fps if written > 0 else 0.0
        with self._lock:
            events = list(self._audio_events)
            self._latest_frame = None
            self._audio_events = []

        self.start_time = 0.0
        self.written_frames = 0
        self.frame_size = None
        self.filepath = None
        self.temp_video_path = None

        if not was_recording or not temp_path or not saved_path or not os.path.exists(temp_path):
            return

        if written == 0:
            os.remove(temp_path)
            return

        print("[REC] Memproses video & audio rekaman...")
        muxed = False
        try:
            muxed = self._mux_audio(temp_path, saved_path, total_duration, events)
        except Exception as exc:
            print(f"[WARNING] Gagal menyatukan audio ({exc}), menyimpan video saja.")

        if muxed:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            print(f"[REC] Rekaman + audio disimpan ({total_duration:.1f}s): {saved_path}")
        else:
            os.replace(temp_path, saved_path)
            print(f"[REC] Rekaman video disimpan ({total_duration:.1f}s): {saved_path}")

    def toggle(self, frame_shape, current_filter="NONE"):
        if self.recording:
            self.stop()
        else:
            self.start(frame_shape, initial_filter=current_filter)


# ==========================================
# 3. FUNGSI VISUAL: HATI NEON & PETIR
# ==========================================
def get_heart_points(cx, cy, scale):
    t = np.linspace(0, 2 * np.pi, 36)
    x = 16 * (np.sin(t) ** 3)
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    pts = np.column_stack((cx + x * scale, cy + y * scale)).astype(np.int32)
    return pts.reshape((-1, 1, 2))


def draw_neon_heart(glow_layer, core_layer, cx, cy, scale, color=(200, 50, 255)):
    pts = get_heart_points(cx, cy, scale)
    cv2.polylines(glow_layer, [pts], isClosed=True, color=color, thickness=6, lineType=cv2.LINE_AA)
    cv2.polylines(core_layer, [pts], isClosed=True, color=(255, 220, 255), thickness=2, lineType=cv2.LINE_AA)


def draw_lightning_bolt(glow_layer, core_layer, start_pt, end_y, thickness=3, depth=0):
    curr_x, curr_y = start_pt
    while curr_y < end_y:
        step_y = random.randint(20, 45)
        step_x = random.randint(-35, 35)
        next_x = curr_x + step_x
        next_y = min(curr_y + step_y, end_y)

        cv2.line(glow_layer, (curr_x, curr_y), (next_x, next_y), (255, 180, 50), thickness + 5, cv2.LINE_AA)
        cv2.line(core_layer, (curr_x, curr_y), (next_x, next_y), (255, 255, 255), max(1, thickness), cv2.LINE_AA)

        if depth < 2 and random.random() < 0.28:
            branch_end_y = min(end_y, next_y + random.randint(80, 200))
            draw_lightning_bolt(glow_layer, core_layer, (next_x, next_y), branch_end_y, max(1, thickness - 1), depth + 1)

        curr_x, curr_y = next_x, next_y


_overlay_cache = {}
_layer_cache = {}


def _get_overlay(shape, bgr_color):
    key = (shape, bgr_color)
    overlay = _overlay_cache.get(key)
    if overlay is None:
        overlay = np.full(shape, bgr_color, dtype=np.uint8)
        _overlay_cache[key] = overlay
    return overlay


def _get_glow_layers(shape):
    layers = _layer_cache.get(shape)
    if layers is None:
        layers = (np.zeros(shape, dtype=np.uint8), np.zeros(shape, dtype=np.uint8))
        _layer_cache[shape] = layers
    else:
        layers[0].fill(0)
        layers[1].fill(0)
    return layers


def blend_neon_layers(frame, glow_layer, core_layer, blur_ksize=(21, 21)):
    h, w = glow_layer.shape[:2]
    small_w = max(1, w // 4)
    small_h = max(1, h // 4)
    small_glow = cv2.resize(glow_layer, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
    k = max(3, (blur_ksize[0] // 4) | 1)
    blurred_small = cv2.GaussianBlur(small_glow, (k, k), 0)
    blurred_glow = cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)
    result = cv2.add(frame, blurred_glow)
    result = cv2.add(result, core_layer)
    return result


# ==========================================
# 4. DETEKSI GESTUR TANGAN (AKURAT & STABIL)
# ==========================================
def get_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def get_palm_size(lm):
    return max(get_distance(lm[0], lm[9]), 1e-5)


def is_finger_extended(lm, tip_idx, palm_size):
    pip_idx = tip_idx - 2
    mcp_idx = tip_idx - 3
    dist_tip_wrist = get_distance(lm[tip_idx], lm[0])
    dist_pip_wrist = get_distance(lm[pip_idx], lm[0])
    dist_tip_mcp = get_distance(lm[tip_idx], lm[mcp_idx])
    return dist_tip_wrist > dist_pip_wrist * 1.12 and dist_tip_mcp > palm_size * 0.50


def is_finger_folded(lm, tip_idx, palm_size):
    pip_idx = tip_idx - 2
    mcp_idx = tip_idx - 3
    dist_tip_wrist = get_distance(lm[tip_idx], lm[0])
    dist_pip_wrist = get_distance(lm[pip_idx], lm[0])
    dist_tip_mcp = get_distance(lm[tip_idx], lm[mcp_idx])
    return dist_tip_wrist < dist_pip_wrist * 1.08 or dist_tip_mcp < palm_size * 0.50


def is_thumbs_down(lm):
    """Jempol mengarah ke bawah, 4 jari lain tertekuk (tahan kemiringan tangan)."""
    palm = get_palm_size(lm)
    thumb_extended = get_distance(lm[4], lm[5]) > palm * 0.45 and get_distance(lm[4], lm[0]) > get_distance(lm[3], lm[0])
    dy = lm[4].y - lm[2].y
    dx = abs(lm[4].x - lm[2].x)
    thumb_down = lm[4].y > lm[3].y and dy > palm * 0.40 and dy > dx * 0.75
    fingers_folded = all(is_finger_folded(lm, tip, palm) for tip in (8, 12, 16, 20))
    return thumb_extended and thumb_down and fingers_folded


def is_metal_sign(lm):
    """Gestur Metal / Rock: Telunjuk (8) & Kelingking (20) naik, Tengah (12) & Manis (16) tertekuk."""
    palm = get_palm_size(lm)
    index_up = is_finger_extended(lm, 8, palm) and lm[8].y < lm[5].y
    pinky_up = is_finger_extended(lm, 20, palm) and lm[20].y < lm[17].y
    middle_down = is_finger_folded(lm, 12, palm)
    ring_down = is_finger_folded(lm, 16, palm)
    return index_up and pinky_up and middle_down and ring_down


def detect_heart_gesture(l1, l2, w, h):
    """Gestur Hati 2 tangan (skala adaptif mengikuti ukuran tangan)."""
    avg_palm = (get_palm_size(l1) + get_palm_size(l2)) * 0.5
    thresh = max(0.075, avg_palm * 0.75)
    index_close = get_distance(l1[8], l2[8]) < thresh
    thumb_close = get_distance(l1[4], l2[4]) < thresh
    top_y = (l1[8].y + l2[8].y) * 0.5
    bottom_y = (l1[4].y + l2[4].y) * 0.5
    if index_close and thumb_close and top_y < bottom_y:
        cx = int(((l1[8].x + l2[8].x + l1[4].x + l2[4].x) * 0.25) * w)
        cy = int(((l1[8].y + l2[8].y + l1[4].y + l2[4].y) * 0.25) * h)
        return True, (cx, cy)
    return False, (w // 2, h // 2)


def detect_gesture(landmarks_list, w, h):
    """Menentukan filter aktif berdasarkan 1 atau 2 tangan yang terdeteksi."""
    if not landmarks_list:
        return "NONE", (w // 2, h // 2)

    if len(landmarks_list) == 2:
        is_heart, center = detect_heart_gesture(landmarks_list[0], landmarks_list[1], w, h)
        if is_heart:
            return "FLYING LOVE", center

    if any(is_thumbs_down(lm) for lm in landmarks_list):
        return "EXTREME THUNDERSTORM", (w // 2, h // 2)

    if any(is_metal_sign(lm) for lm in landmarks_list):
        return "CYBERPUNK LASER CLUB", (w // 2, h // 2)

    return "NONE", (w // 2, h // 2)


class GestureStabilizer:
    """Mencegah filter dan audio berkedip saat gestur berubah cepat atau 1 frame terlewat."""

    def __init__(self, hold_seconds=GESTURE_HOLD_SECONDS, confirm_frames=2):
        self.hold_seconds = hold_seconds
        self.confirm_frames = confirm_frames
        self.current = "NONE"
        self.candidate = "NONE"
        self.candidate_count = 0
        self.last_active_time = 0.0

    def update(self, raw_gesture, now=None):
        if now is None:
            now = time.perf_counter()

        if raw_gesture != "NONE":
            self.last_active_time = now
            if raw_gesture == self.current:
                self.candidate = raw_gesture
                self.candidate_count = 0
                return self.current

            if raw_gesture == self.candidate:
                self.candidate_count += 1
            else:
                self.candidate = raw_gesture
                self.candidate_count = 1

            if self.candidate_count >= self.confirm_frames:
                self.current = raw_gesture
                self.candidate_count = 0
            return self.current

        if self.current != "NONE" and (now - self.last_active_time) <= self.hold_seconds:
            return self.current

        self.current = "NONE"
        self.candidate = "NONE"
        self.candidate_count = 0
        return self.current


# ==========================================
# 5. EFEK FILTER UTAMA
# ==========================================
rain_drops = []
flying_hearts = []


def apply_thunderstorm(frame):
    h, w, _ = frame.shape
    if not rain_drops:
        for _ in range(100):
            rain_drops.append([random.randint(0, w), random.randint(0, h), random.randint(18, 30)])

    blue_overlay = _get_overlay(frame.shape, (140, 50, 15))
    frame = cv2.addWeighted(frame, 0.72, blue_overlay, 0.28, 0)

    for drop in rain_drops:
        x, y, speed = drop
        cv2.line(frame, (x, y), (x - 6, y + 22), (220, 235, 255), 1, cv2.LINE_AA)
        drop[0] -= 4
        drop[1] += speed
        if drop[1] > h or drop[0] < 0:
            drop[0] = random.randint(0, w + 150)
            drop[1] = random.randint(-60, 0)

    if random.random() < 0.12:
        glow_layer, core_layer = _get_glow_layers(frame.shape)
        start_x = random.randint(int(w * 0.15), int(w * 0.85))
        draw_lightning_bolt(glow_layer, core_layer, (start_x, 0), int(h * random.uniform(0.65, 0.95)), thickness=3)
        flash = _get_overlay(frame.shape, (255, 240, 220))
        frame = cv2.addWeighted(frame, 0.82, flash, 0.18, 0)
        frame = blend_neon_layers(frame, glow_layer, core_layer, blur_ksize=(25, 25))

    return frame


def apply_flying_love(frame, center_x, center_y):
    pink_overlay = _get_overlay(frame.shape, (160, 40, 220))
    frame = cv2.addWeighted(frame, 0.78, pink_overlay, 0.22, 0)

    neon_colors = [(200, 50, 255), (150, 30, 255), (255, 80, 220), (180, 100, 255)]
    if len(flying_hearts) < 30 and random.random() < 0.6:
        flying_hearts.append([
            center_x + random.randint(-50, 50),
            center_y + random.randint(-20, 20),
            random.uniform(3.5, 8.0),
            random.uniform(0.7, 1.8),
            random.uniform(0, 6.28),
            random.choice(neon_colors),
        ])

    glow_layer, core_layer = _get_glow_layers(frame.shape)

    for heart in flying_hearts[:]:
        hx, hy, speed, scale, phase, color = heart
        draw_neon_heart(glow_layer, core_layer, int(hx), int(hy), scale, color)
        heart[1] -= speed
        heart[0] += math.sin(hy * 0.04 + phase) * 2.5
        if heart[1] < -40:
            flying_hearts.remove(heart)

    return blend_neon_layers(frame, glow_layer, core_layer, blur_ksize=(19, 19))


def apply_cyberpunk_club(frame):
    h, w, _ = frame.shape
    glow_layer, core_layer = _get_glow_layers(frame.shape)

    cx, cy = w // 2, 45
    colors = [(255, 0, 255), (0, 255, 255), (0, 255, 100), (255, 100, 0)]

    for _ in range(8):
        col = random.choice(colors)
        end_x = random.randint(0, w)
        end_y = random.randint(h // 2, h)
        cv2.line(glow_layer, (cx, cy), (end_x, end_y), col, 5, cv2.LINE_AA)
        cv2.line(core_layer, (cx, cy), (end_x, end_y), (255, 255, 255), 1, cv2.LINE_AA)

    num_bars = 18
    bar_w = w // num_bars
    for i in range(num_bars):
        bar_h = random.randint(25, 130)
        col = colors[i % len(colors)]
        cv2.rectangle(glow_layer, (i * bar_w + 6, h - bar_h), ((i + 1) * bar_w - 6, h), col, -1)

    frame = blend_neon_layers(frame, glow_layer, core_layer, blur_ksize=(15, 15))
    cv2.circle(frame, (cx, cy), 28, (220, 220, 220), -1)
    cv2.circle(frame, (cx, cy), 28, (255, 255, 255), 2)
    return frame


# ==========================================
# 6. MAIN LOOP
# ==========================================
def main():
    model_path = ensure_hand_landmarker_model(MODEL_FILE)
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cam = AsyncCamera(0)
    tracker = AsyncHandTracker(options)
    recorder = AutoRecorder(output_dir=RECORDINGS_DIR, fps=RECORD_FPS)
    stabilizer = GestureStabilizer(hold_seconds=GESTURE_HOLD_SECONDS, confirm_frames=2)

    mirror_mode = True
    prev_time = time.perf_counter()
    fps_smooth = 0.0
    last_frame_id = 0
    empty_frames = 0
    window_name = "Hand Tracking Filter - Audio Sync"
    recording_started = False

    # Menyimpan state filter sebelumnya agar lagu tidak restart tiap frame
    last_audio_filter = "NONE"

    try:
        while True:
            ret, frame, frame_id = cam.read(last_frame_id=last_frame_id, timeout=0.033)
            if not ret or frame is None:
                empty_frames += 1
                if empty_frames > 200:
                    print("[ERROR] Kamera tidak mengirim frame. Menghentikan program.")
                    break
                time.sleep(0.01)
                continue
            empty_frames = 0

            if mirror_mode:
                frame = cv2.flip(frame, 1)

            if AUTO_RECORD and not recording_started:
                recorder.start(frame.shape, initial_filter=last_audio_filter)
                recording_started = True

            if frame_id != last_frame_id:
                tracker.submit(frame)
                last_frame_id = frame_id

            h, w, _ = frame.shape
            landmarks_list = tracker.get_latest()

            raw_filter, love_center = detect_gesture(landmarks_list, w, h)
            active_filter = stabilizer.update(raw_filter)

            if landmarks_list:
                # Warna wireframe tangan
                wire_color = (0, 255, 255)
                if active_filter == "EXTREME THUNDERSTORM":
                    wire_color = (255, 200, 50)
                elif active_filter == "FLYING LOVE":
                    wire_color = (255, 100, 255)
                elif active_filter == "CYBERPUNK LASER CLUB":
                    wire_color = (0, 255, 100)

                landmark_spec = vision.drawing_utils.DrawingSpec(color=wire_color, thickness=2, circle_radius=2)
                connection_spec = vision.drawing_utils.DrawingSpec(color=wire_color, thickness=2)
                for hand_lms in landmarks_list:
                    vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_lms,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        landmark_spec,
                        connection_spec,
                    )

            # Kontrol Audio: hanya ubah lagu jika gestur berubah
            if active_filter != last_audio_filter:
                play_filter_audio(active_filter)
                recorder.record_audio_event(active_filter)
                last_audio_filter = active_filter

            # Terapkan filter visual
            if active_filter == "EXTREME THUNDERSTORM":
                frame = apply_thunderstorm(frame)
            elif active_filter == "FLYING LOVE":
                frame = apply_flying_love(frame, love_center[0], love_center[1])
            elif active_filter == "CYBERPUNK LASER CLUB":
                frame = apply_cyberpunk_club(frame)
            else:
                flying_hearts.clear()

            if active_filter != "NONE":
                cv2.putText(frame, f"FILTER: {active_filter}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # Rekam output bersih (kamera + wireframe + filter) sebelum overlay HUD kontrol
            recorder.write(frame)

            # Hitung & tampilkan FPS + status REC + HUD
            curr_time = time.perf_counter()
            inst_fps = 1.0 / max(curr_time - prev_time, 0.001)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
            prev_time = curr_time

            if recorder.recording:
                rec_sec = int(recorder.elapsed_seconds())
                rec_text = f"REC {rec_sec // 60:02d}:{rec_sec % 60:02d}"
                if int(curr_time * 2) % 2 == 0:
                    cv2.circle(frame, (w - 115, 28), 6, (0, 0, 255), -1)
                cv2.putText(frame, rec_text, (w - 100, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            audio_status = "ON" if audio_ready else "NO FILE"
            rec_status = "REC" if recorder.recording else "OFF"
            cv2.putText(
                frame,
                f"FPS: {int(fps_smooth)} | Audio: {audio_status} | {rec_status} | [R] Rec | [M] Mirror | [Q] Keluar",
                (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("m"):
                mirror_mode = not mirror_mode
                tracker.clear_latest()
            elif key == ord("r"):
                recorder.toggle(frame.shape, last_audio_filter)

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        recorder.stop()
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
            pygame.mixer.quit()
        tracker.release()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()