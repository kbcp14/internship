"""
Namma Railway - Core Surveillance & AI Analytics Engine.
======================================================
AI-Powered Railway Station Surveillance and Crowd Monitoring System.

Features:
- Dynamic Railway Video Library (MP4, AVI, MOV, MKV auto-detection)
- YOLOv8 Real-time Person Detection & ByteTrack Persistent Tracking
- Custom Restricted Boundary Polygon with Outside-to-Inside Crossing Detection
- Automatic Local Snapshot Capturing (alerts/intrusion, alerts/overcrowding)
- Telegram Image Alert Integration (Environment / UI configured)
- Perspective-Aware DBSCAN Crowd Clustering & Density Analytics (Low, Medium, High, Critical)
- Robust Resource Management for 60+ Video Demonstrations
"""

from __future__ import annotations

import glob
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Suppress noisy OpenCV backend warnings
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

import cv2
import numpy as np
import requests

# Try to load python-dotenv if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    from sklearn.cluster import DBSCAN
except ImportError:
    DBSCAN = None

# Import our IncidentManager
try:
    from reports_generator import IncidentManager
except ImportError:
    IncidentManager = None


# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
# Telegram credentials read from environment variables (disabled if unset)
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

DEFAULT_CONF = float(os.getenv("DEFAULT_CONFIDENCE", "0.20"))
DEFAULT_LOITER_SECONDS = int(os.getenv("DEFAULT_LOITER_SECONDS", "3"))
DEFAULT_ALERT_COOLDOWN = float(os.getenv("ALERT_COOLDOWN_SECONDS", "5.0"))
LIVE_MAX_WIDTH = 800
DBSCAN_EPS = 1.25

# Color constants (BGR for OpenCV)
COLOR_GREEN = (0, 220, 80)
COLOR_RED = (40, 40, 240)
COLOR_YELLOW = (0, 215, 255)
COLOR_ORANGE = (0, 140, 255)
COLOR_TEAL = (235, 175, 20)
COLOR_WHITE = (255, 255, 255)
COLOR_DARK = (20, 20, 20)

# Project Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(BASE_DIR, "railway_videos")
INTRUSION_ALERT_DIR = os.path.join(BASE_DIR, "alerts", "intrusion")
CROWD_ALERT_DIR = os.path.join(BASE_DIR, "alerts", "overcrowding")
ZONE_CONFIG_DIR = os.path.join(BASE_DIR, "zone_config")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODELS_DIR = os.path.join(BASE_DIR, "models")

for d in [VIDEO_DIR, INTRUSION_ALERT_DIR, CROWD_ALERT_DIR, ZONE_CONFIG_DIR, REPORTS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)


def safe_execute(func, *args, **kwargs):
    """Safely run a function and swallow errors (best-effort tasks)."""
    try:
        return func(*args, **kwargs)
    except Exception:
        return None


# ==============================================================================
# VIDEO LIBRARY MANAGER
# ==============================================================================
_VIDEO_CACHE = {}


def get_video_metadata(video_path: str) -> dict:
    """Retrieve video file metadata (resolution, duration, fps, size)."""
    mtime = os.path.getmtime(video_path)
    if video_path in _VIDEO_CACHE and _VIDEO_CACHE[video_path].get("mtime") == mtime:
        return _VIDEO_CACHE[video_path]

    meta = {
        "mtime": mtime,
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "frame_count": 0,
        "duration_sec": 0,
        "size_mb": round(os.path.getsize(video_path) / (1024 * 1024), 2),
    }
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        meta["fps"] = round(fps, 2) if fps > 0 else 30.0
        meta["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if meta["fps"] > 0:
            meta["duration_sec"] = int(meta["frame_count"] / meta["fps"])
        cap.release()
    _VIDEO_CACHE[video_path] = meta
    return meta


def scan_railway_videos(include_live: bool = True) -> Dict[str, dict]:
    """
    Dynamically scan the railway_videos folder for MP4, AVI, MOV, MKV files.
    Returns a dictionary of sources matching the SOURCES structure.
    """
    sources = {}
    valid_extensions = (".mp4", ".avi", ".mov", ".mkv")

    # Ensure railway_videos exists and has sample videos if empty
    os.makedirs(VIDEO_DIR, exist_ok=True)

    files = []
    try:
        for entry in os.listdir(VIDEO_DIR):
            if entry.lower().endswith(valid_extensions):
                files.append(entry)
    except Exception as e:
        print(f"[VideoLibrary] Error listing {VIDEO_DIR}: {e}")

    # Fallback: check root directory for test_video.mp4 and crowd_video.mp4
    for root_video in ["test_video.mp4", "crowd_video.mp4"]:
        root_path = os.path.join(BASE_DIR, root_video)
        dest_path = os.path.join(VIDEO_DIR, root_video)
        if os.path.exists(root_path) and not os.path.exists(dest_path):
            safe_execute(lambda: __import__("shutil").copy2(root_path, dest_path))
            if root_video not in files:
                files.append(root_video)

    files.sort(key=lambda x: x.lower())

    for fname in files:
        fpath = os.path.join(VIDEO_DIR, fname)
        base_name, _ = os.path.splitext(fname)
        key = f"video_{base_name.replace(' ', '_')}"
        zone_file = os.path.join(ZONE_CONFIG_DIR, f"{base_name}.json")

        # Friendly label
        clean_title = base_name.replace("_", " ").title()
        label = f"Platform Cam - {clean_title}"

        # Model preference
        model_name = "yolov8m.pt" if os.path.exists(os.path.join(MODELS_DIR, "yolov8m.pt")) or os.path.exists("yolov8m.pt") else "yolov8n.pt"

        sources[key] = {
            "key": key,
            "filename": fname,
            "label": label,
            "path": fpath,
            "zone_file": zone_file,
            "model": model_name,
            "crowd_mode": "dbscan",
            "crowd_size": 3,
            "is_live": False,
        }

    # Live camera option
    if include_live:
        sources["live_cam"] = {
            "key": "live_cam",
            "filename": "Live Webcam",
            "label": "Live Railway CCTV (Webcam)",
            "path": 0,
            "zone_file": os.path.join(ZONE_CONFIG_DIR, "zone_live.json"),
            "model": "yolov8n.pt",
            "crowd_mode": "count",
            "crowd_size": 4,
            "is_live": True,
        }

    return sources


# Dynamic SOURCES dictionary initialized on module load
SOURCES = scan_railway_videos()


def get_sources_dict():
    """Return the fresh up-to-date sources dictionary."""
    global SOURCES
    SOURCES = scan_railway_videos()
    return SOURCES


def source_labels():
    return {v["label"]: k for k, v in get_sources_dict().items()}


# ==============================================================================
# VIDEO CAPTURE & WEBCAM PROBING
# ==============================================================================
def open_capture(source, is_live=False):
    """Open video file or webcam stream with optimal Windows backend."""
    if is_live:
        idx = int(source) if str(source).isdigit() else source
        if os.name == "nt":
            for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    return cap
                safe_execute(cap.release)
            return cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        return cv2.VideoCapture(idx)
    return cv2.VideoCapture(source)


def is_blank(frame):
    """Check if frame is black or empty."""
    if frame is None or frame.size == 0:
        return True
    return float(frame.mean()) < 8.0 or float(frame.std()) < 3.0


def warm_up(cap, seconds=2.0):
    """Wait for camera exposure/white balance to settle."""
    deadline = time.time() + seconds
    last = None
    while time.time() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            last = frame
            if not is_blank(frame):
                return frame
        time.sleep(0.04)
    return last


# ==============================================================================
# PERSPECTIVE DISTANCE FOR CROWD CLUSTERING
# ==============================================================================
def perspective_distance(person1, person2):
    """
    Scale-invariant distance between 2 people measured in body heights.
    person = [center_x, center_y, box_height]
    """
    avg_height = (person1[2] + person2[2]) / 2.0
    if avg_height <= 0:
        return 9999.0
    dx = person1[0] - person2[0]
    dy = person1[1] - person2[1]
    return float(np.sqrt(dx * dx + dy * dy) / avg_height)


# ==============================================================================
# TELEGRAM ALERT SYSTEM
# ==============================================================================
class TelegramBot:
    """Sends rich annotated surveillance alerts to Telegram with rate limiting."""

    def __init__(self, token=None, chat_id=None, cooldown=DEFAULT_ALERT_COOLDOWN):
        self.token = token or TELEGRAM_TOKEN
        self.chat_id = chat_id or TELEGRAM_CHAT_ID
        self.cooldown = cooldown
        self.last_sent_time = 0.0
        self.notifications_active = True
        self.enabled = bool(self.token and self.chat_id)
        self.last_error = None
        self.sent_count = 0
        self.update_id = 0
        self._connected = False
        if self.enabled:
            threading.Thread(target=self._test_connection_async, daemon=True).start()

    def update_credentials(self, token: str, chat_id: str):
        self.token = token.strip()
        self.chat_id = chat_id.strip()
        self.enabled = bool(self.token and self.chat_id)
        if self.enabled:
            self._test_connection_async()

    def _test_connection_async(self):
        self._connected, msg = self.check_connection()

    def check_connection(self) -> Tuple[bool, str]:
        if not (self.token and self.chat_id):
            return False, "Token or Chat ID not configured."
        try:
            url = f"https://api.telegram.org/bot{self.token}/getMe"
            res = requests.get(url, timeout=6).json()
            if res.get("ok"):
                username = res.get("result", {}).get("username", "AlertBot")
                self._connected = True
                return True, f"Connected to @{username}"
            else:
                self._connected = False
                return False, res.get("description", "Authentication failed")
        except Exception as e:
            self._connected = False
            return False, f"Network error: {str(e)}"

    @property
    def is_connected(self) -> bool:
        return self._connected

    def send_intrusion_alert(
        self,
        frame: np.ndarray,
        video_name: str,
        camera_id: str,
        track_id: Optional[int],
        total_people: int,
        timestamp_str: Optional[str] = None,
    ) -> bool:
        """
        Send intrusion alert snapshot matching the exact format:
        RAILWAYGUARD AI – INTRUSION ALERT
        Location: Railway Station
        Video: Selected Video Name
        Camera: Selected Video Identifier
        Person ID: Tracking ID
        Event: Restricted Boundary Crossed
        Time: Date and Time
        People Detected: Total Count
        Status: Intrusion Detected
        """
        if not (self.enabled and self.notifications_active and self.token and self.chat_id):
            return False
        if time.time() - self.last_sent_time < self.cooldown:
            return False

        success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not success:
            return False

        self.last_sent_time = time.time()
        self.sent_count += 1
        t_str = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        caption = (
            "🚨 *RAILWAYGUARD AI – INTRUSION ALERT*\n\n"
            "📍 *Location:* Railway Station\n"
            f"📹 *Video:* {video_name}\n"
            f"🎥 *Camera:* {camera_id}\n"
            f"👤 *Person ID:* {track_id if track_id is not None else 'Unassigned'}\n"
            "⚠️ *Event:* Restricted Boundary Crossed\n"
            f"🕒 *Time:* {t_str}\n"
            f"👥 *People Detected:* {total_people}\n"
            "🔴 *Status:* Intrusion Detected"
        )

        def upload():
            try:
                requests.post(
                    f"https://api.telegram.org/bot{self.token}/sendPhoto",
                    data={"chat_id": self.chat_id, "caption": caption, "parse_mode": "Markdown"},
                    files={"photo": ("intrusion_alert.jpg", encoded.tobytes(), "image/jpeg")},
                    timeout=12,
                )
            except Exception as exc:
                self.last_error = str(exc)

        threading.Thread(target=upload, daemon=True).start()
        return True

    def send_crowd_alert(
        self,
        frame: np.ndarray,
        video_name: str,
        camera_id: str,
        total_people: int,
        cluster_sizes: List[int],
        timestamp_str: Optional[str] = None,
    ) -> bool:
        """Send crowd warning alert photo."""
        if not (self.enabled and self.notifications_active and self.token and self.chat_id):
            return False
        if time.time() - self.last_sent_time < self.cooldown:
            return False

        success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not success:
            return False

        self.last_sent_time = time.time()
        self.sent_count += 1
        t_str = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        clusters_txt = ", ".join(f"Group {i+1}: {sz}p" for i, sz in enumerate(cluster_sizes))
        caption = (
            "⚠️ *RAILWAYGUARD AI – OVERCROWD ALERT*\n\n"
            "📍 *Location:* Railway Station Concourse / Platform\n"
            f"📹 *Video:* {video_name}\n"
            f"🎥 *Camera:* {camera_id}\n"
            f"👥 *Total People:* {total_people}\n"
            f"📊 *Clusters:* {clusters_txt or 'High Density'}\n"
            f"🕒 *Time:* {t_str}\n"
            "🟠 *Status:* Overcrowding Threshold Exceeded"
        )

        def upload():
            try:
                requests.post(
                    f"https://api.telegram.org/bot{self.token}/sendPhoto",
                    data={"chat_id": self.chat_id, "caption": caption, "parse_mode": "Markdown"},
                    files={"photo": ("crowd_alert.jpg", encoded.tobytes(), "image/jpeg")},
                    timeout=12,
                )
            except Exception as exc:
                self.last_error = str(exc)

        threading.Thread(target=upload, daemon=True).start()
        return True


# ==============================================================================
# AUDIO ALARM MANAGER
# ==============================================================================
class AudioManager:
    """Plays alert.mp3 through pygame, with fallback to system beep."""

    def __init__(self, sound_file="alert.mp3"):
        os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
        self.use_pygame = False
        self.last_beep_time = 0.0
        try:
            import pygame
            pygame.mixer.init()
            if os.path.exists(sound_file):
                self.alarm_sound = pygame.mixer.Sound(sound_file)
                self.use_pygame = True
        except Exception:
            pass

    def start_alert(self):
        if self.use_pygame:
            import pygame
            if not pygame.mixer.get_busy():
                safe_execute(self.alarm_sound.play)
        elif time.time() - self.last_beep_time > 2.5:
            self.last_beep_time = time.time()
            if os.name == "nt":
                threading.Thread(
                    target=lambda: safe_execute(lambda: __import__("winsound").Beep(1000, 1000)),
                    daemon=True,
                ).start()

    def stop_alert(self):
        if self.use_pygame:
            safe_execute(lambda: __import__("pygame").mixer.stop())


# ==============================================================================
# ASYNC CAMERA STREAM FOR WEBCAM
# ==============================================================================
class CameraStream:
    """Reads camera continuously in background thread to eliminate latency."""

    def __init__(self, cap):
        self.cap = cap
        self.frame = None
        self.seq = 0
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame
                self.seq += 1

    def read(self, last_seq=None, timeout=0.5):
        deadline = time.time() + timeout
        while True:
            with self.lock:
                frame, seq = self.frame, self.seq
            if frame is not None and (last_seq is None or seq != last_seq):
                return True, frame, seq
            if time.time() > deadline:
                return (frame is not None), frame, seq
            time.sleep(0.005)

    def stop(self):
        self.running = False
        safe_execute(self.thread.join, 1.0)


# ==============================================================================
# CAMERA DRIFT COMPENSATION (ZoneStabiliser)
# ==============================================================================
class ZoneStabiliser:
    """Compensates for handheld or panning camera drift using optical flow."""

    IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)

    def __init__(self, scale=0.5, max_corners=350, min_points=12):
        self.scale = float(scale)
        self.max_corners = max_corners
        self.min_points = min_points
        self.reset()

    def reset(self):
        self.prev_gray = None
        self.M = self.IDENTITY.copy()
        self.lost_frames = 0

    @staticmethod
    def _compose(a, b):
        a3 = np.vstack([a, [0, 0, 1]])
        b3 = np.vstack([b, [0, 0, 1]])
        return (a3 @ b3)[:2].astype(np.float32)

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

        if self.prev_gray is None:
            self.prev_gray = small
            return self.M

        p0 = cv2.goodFeaturesToTrack(self.prev_gray, self.max_corners, qualityLevel=0.01, minDistance=8, blockSize=7)
        if p0 is not None and len(p0) >= self.min_points:
            p1, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, small, p0, None, winSize=(21, 21), maxLevel=3)
            if p1 is not None and status is not None:
                ok = status.reshape(-1) == 1
                a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
                if len(a) >= self.min_points:
                    step, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                    if step is not None and inliers is not None and int(inliers.sum()) >= self.min_points // 2:
                        step = step.astype(np.float32).copy()
                        step[0, 2] /= self.scale
                        step[1, 2] /= self.scale
                        self.M = self._compose(step, self.M)
                        self.lost_frames = 0
                    else:
                        self.lost_frames += 1
                else:
                    self.lost_frames += 1
        else:
            self.lost_frames += 1

        self.prev_gray = small
        return self.M


# ==============================================================================
# RESTRICTED ZONE MANAGER
# ==============================================================================
class ZoneManager:
    """
    Manages custom polygon boundaries per video file.
    Saves/loads boundary to zone_config/<video_name>.json.
    """

    def __init__(self, save_file: str = "zone_video.json"):
        # Normalize save path into zone_config folder if not absolute
        if not os.path.isabs(save_file) and not save_file.startswith("zone_config"):
            save_file = os.path.join(ZONE_CONFIG_DIR, os.path.basename(save_file))
        self.save_file = save_file
        self.polygon_points = None
        self.ref_w = 0
        self.ref_h = 0
        self._scaled = None
        self._scaled_key = None
        self.transform = None
        self.load()

    def load(self):
        try:
            if os.path.exists(self.save_file):
                with open(self.save_file, "r") as f:
                    data = json.load(f)
                if data.get("p"):
                    self.set_zone(data["p"], frame_size=(data.get("w", 0), data.get("h", 0)), save=False)
        except Exception as e:
            print(f"[ZoneManager] Error loading zone from {self.save_file}: {e}")

    @property
    def has_zone(self) -> bool:
        return self.polygon_points is not None and len(self.polygon_points) >= 3

    @property
    def points(self) -> List[List[int]]:
        if self.polygon_points is None:
            return []
        return [[int(p[0][0]), int(p[0][1])] for p in self.polygon_points]

    def set_zone(self, points, frame_size=None, save=True) -> bool:
        if points is None or len(points) < 3:
            return False
        self.polygon_points = np.array(points, np.int32).reshape((-1, 1, 2))
        if frame_size:
            self.ref_w, self.ref_h = int(frame_size[0]), int(frame_size[1])
        self._scaled = None
        self._scaled_key = None
        if save:
            payload = {
                "p": [[int(x), int(y)] for x, y in points],
                "w": int(self.ref_w),
                "h": int(self.ref_h),
            }
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.save_file)), exist_ok=True)
                with open(self.save_file, "w") as fh:
                    json.dump(payload, fh, indent=2)
            except Exception as e:
                print(f"[ZoneManager] Error saving zone: {e}")
        return True

    def clear_zone(self):
        self.polygon_points = None
        self.ref_w = self.ref_h = 0
        self._scaled = None
        self._scaled_key = None
        if os.path.exists(self.save_file):
            safe_execute(os.remove, self.save_file)

    def polygon_for(self, shape) -> Optional[np.ndarray]:
        if self.polygon_points is None:
            return None
        if shape is None or not self.ref_w or not self.ref_h:
            return self._warp(self.polygon_points)
        h, w = shape[0], shape[1]
        if (w, h) == (self.ref_w, self.ref_h):
            return self._warp(self.polygon_points)
        if self._scaled_key != (w, h):
            sx = w / float(self.ref_w)
            sy = h / float(self.ref_h)
            self._scaled = (self.polygon_points.astype(np.float64) * np.array([sx, sy])).astype(np.int32)
            self._scaled_key = (w, h)
        return self._warp(self._scaled)

    def _warp(self, poly):
        if poly is None or self.transform is None:
            return poly
        pts = poly.reshape(-1, 1, 2).astype(np.float32)
        return cv2.transform(pts, self.transform).astype(np.int32)

    def is_inside(self, x1, y1, x2, y2, shape=None) -> bool:
        """
        Check if a person box overlaps or has their feet/center inside the polygon.
        """
        poly = self.polygon_for(shape)
        if poly is None:
            return False

        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        pts = poly.reshape(-1, 2)
        # Bounding box quick rejection
        if (pts[:, 0].max() < x1 or pts[:, 0].min() > x2 or pts[:, 1].max() < y1 or pts[:, 1].min() > y2):
            return False

        # 1. Test key person anchor points: feet (bottom center), center, bottom corners
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        feet_y = y2 - max(2, int((y2 - y1) * 0.05))

        for px, py in [(cx, feet_y), (cx, cy), (x1, feet_y), (x2, feet_y)]:
            if cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0:
                return True

        # 2. Polygon vertex inside the person box
        for px, py in pts:
            if x1 <= px <= x2 and y1 <= py <= y2:
                return True

        # 3. Check representative box points
        for px, py in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
            if cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0:
                return True

        return False

    def draw_zone(self, frame: np.ndarray) -> np.ndarray:
        """Draw translucent red fill for restricted zone."""
        poly = self.polygon_for(frame.shape)
        if poly is None:
            return frame
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], COLOR_RED)
        cv2.addWeighted(overlay, 0.28, frame, 0.72, 0, frame)
        return frame

    def draw_outline(self, frame: np.ndarray) -> np.ndarray:
        """Draw crisp boundary outline with hazard pattern."""
        poly = self.polygon_for(frame.shape)
        if poly is None:
            return frame
        cv2.polylines(frame, [poly], True, COLOR_WHITE, 3, cv2.LINE_AA)
        cv2.polylines(frame, [poly], True, COLOR_RED, 2, cv2.LINE_AA)

        # Draw a small "RESTRICTED BOUNDARY" text label near the first vertex
        pts = poly.reshape(-1, 2)
        if len(pts) > 0:
            lx, ly = int(pts[0][0]), max(20, int(pts[0][1]) - 8)
            cv2.putText(frame, "RESTRICTED ZONE", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_RED, 2, cv2.LINE_AA)
            cv2.putText(frame, "RESTRICTED ZONE", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)
        return frame


# ==============================================================================
# PER-FRAME RESULT & STATS
# ==============================================================================
@dataclass
class FrameStats:
    total_people: int = 0
    people_in_zone: int = 0
    is_overcrowded: bool = False
    crowd_density_level: str = "Low"     # Low, Medium, High, Critical
    crowd_density_color: str = "#22c55e" # Green, Yellow, Orange, Red
    cluster_sizes: list = field(default_factory=list)
    track_ids: list = field(default_factory=list)
    intrusion_alert: bool = False
    new_intrusion_events: list = field(default_factory=list) # List of intruder IDs that crossed this frame
    crowd_alert: bool = False
    crowd_countdown: int = 0
    telegram_sent: bool = False
    fps: float = 0.0
    position_sec: int = 0
    duration_sec: int = 0

    @property
    def crowd_count(self) -> int:
        return len(self.cluster_sizes)

    @property
    def alarm(self) -> bool:
        return self.intrusion_alert or self.crowd_alert


def draw_person_chip(frame, box, track_id, is_inside, scale=None):
    """Draw professional tracking tag above person bounding box."""
    box_h = max(1, int(box[3]) - int(box[1]))
    if scale is None:
        scale = min(0.46, max(0.28, box_h / 320.0))
    thickness = 1 if scale < 0.40 else 2

    tag_text = f"ID #{track_id}" if track_id is not None else "DETECT"
    if is_inside:
        tag_text = f"⚠️ INTRUDER {tag_text}"

    (tw, th), base = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x1, y1 = int(box[0]), int(box[1])
    pad_x, pad_y = 5, 3
    chip_h = th + base + pad_y * 2
    top = max(1, y1 - chip_h - 2)

    h, w = frame.shape[:2]
    x1 = max(0, min(x1, w - tw - pad_x * 2 - 2))

    bg_color = COLOR_RED if is_inside else COLOR_TEAL
    text_color = COLOR_WHITE if is_inside else COLOR_DARK

    cv2.rectangle(frame, (x1, top), (x1 + tw + pad_x * 2, top + chip_h), bg_color, -1)
    cv2.rectangle(frame, (x1, top), (x1 + tw + pad_x * 2, top + chip_h), COLOR_WHITE, 1)
    cv2.putText(
        frame,
        tag_text,
        (x1 + pad_x, top + chip_h - base - pad_y + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    return frame


# ==============================================================================
# CORE SURVEILLANCE ENGINE
# ==============================================================================
class SurveillanceEngine:
    """
    Core AI Surveillance Engine.
    Controls capture, YOLOv8 tracking, boundary-crossing state machine,
    DBSCAN crowd density analytics, snapshot persistence and alerting.
    """

    def __init__(
        self,
        source_key: str = "video_platform_track_cam1",
        cam_index: int = 0,
        model=None,
        bot=None,
        crowd_size: Optional[int] = None,
        loiter_seconds: int = DEFAULT_LOITER_SECONDS,
        conf: float = DEFAULT_CONF,
        alert_cooldown: float = DEFAULT_ALERT_COOLDOWN,
        enable_zone: bool = True,
        enable_crowd: bool = True,
        incident_mgr=None,
    ):
        sources = get_sources_dict()
        if source_key not in sources:
            # Fall back to first available source
            source_key = list(sources.keys())[0] if sources else "live_cam"

        self.key = source_key
        self.cfg = dict(sources[source_key])
        self.is_live = self.cfg["is_live"]
        self.source = cam_index if self.is_live else self.cfg["path"]
        self.video_name = self.cfg.get("filename", os.path.basename(str(self.source)))
        self.camera_id = self.cfg.get("label", "Platform Cam 1")

        self.crowd_mode = self.cfg.get("crowd_mode", "dbscan")
        self.crowd_size = int(crowd_size or self.cfg.get("crowd_size", 3))
        self.loiter_seconds = loiter_seconds
        self.conf = conf
        self.alert_cooldown = alert_cooldown
        self.enable_zone = enable_zone
        self.enable_crowd = enable_crowd

        self.zone = ZoneManager(self.cfg["zone_file"])
        self.stabilise = not self.is_live
        self.max_width = LIVE_MAX_WIDTH if self.is_live else 0
        self.stab = ZoneStabiliser()
        self.bot = bot if bot is not None else TelegramBot()
        self.audio = None
        self.incident_mgr = incident_mgr if incident_mgr is not None else (IncidentManager() if IncidentManager else None)

        self._model = model
        self.cap = None
        self.stream = None
        self._seq = None
        self.crowd_start_time = None
        self._last_frame_time = None
        self.frame_count = 0

        # Boundary-Crossing State Machine:
        # Maps track_id -> {'state': 'outside' | 'inside', 'last_alert': float, 'last_seen': float}
        self.person_states: Dict[int, dict] = {}
        self.last_crowd_alert_time = 0.0

    @property
    def model(self):
        if self._model is None:
            if YOLO is None:
                raise RuntimeError("ultralytics is not installed - pip install ultralytics")
            # Try model in models/ folder first, then root
            m_path = self.cfg["model"]
            candidate_paths = [
                os.path.join(MODELS_DIR, m_path),
                m_path,
                os.path.join(MODELS_DIR, "yolov8n.pt"),
                "yolov8n.pt",
            ]
            loaded = False
            for p in candidate_paths:
                if os.path.exists(p):
                    self._model = YOLO(p)
                    loaded = True
                    break
            if not loaded:
                self._model = YOLO("yolov8n.pt")  # will download if needed
        return self._model

    def open(self):
        """Open capture cleanly."""
        if self.cap is not None and self.cap.isOpened():
            return True

        if not self.is_live and not os.path.exists(str(self.source)):
            raise FileNotFoundError(f"Video file '{self.source}' not found. Please upload or place it in railway_videos.")

        self.cap = open_capture(self.source, self.is_live)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}.")

        if self.is_live:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            first = warm_up(self.cap)
            if is_blank(first):
                self.release()
                raise RuntimeError("Webcam opened but only sending black frames.")
            self.stream = CameraStream(self.cap)
            self._seq = None

        self.stab.reset()
        self.zone.transform = None
        self.person_states.clear()
        return True

    def release(self):
        """Release all capture resources cleanly."""
        if self.stream is not None:
            safe_execute(self.stream.stop)
            self.stream = None
        if self.cap is not None:
            safe_execute(self.cap.release)
            self.cap = None
        if self.audio:
            self.audio.stop_alert()

    def restart(self):
        """Rewind video to start and reset tracking state."""
        if self.cap is not None and not self.is_live:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.stab.reset()
        self.zone.transform = None
        self.person_states.clear()
        self.crowd_start_time = None

    def seek_seconds(self, seconds: int):
        if self.cap is None or self.is_live:
            return
        fps = max(1, int(self.cap.get(cv2.CAP_PROP_FPS)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(seconds) * fps)
        self.stab.reset()
        self.zone.transform = None

    def _fit(self, frame):
        if frame is None or not self.max_width:
            return frame
        h, w = frame.shape[:2]
        if w <= self.max_width:
            return frame
        scale = self.max_width / float(w)
        return cv2.resize(frame, (self.max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)

    def read(self, skip=0):
        if self.cap is None:
            self.open()

        if self.stream is not None:
            ok, frame, seq = self.stream.read(self._seq)
            self._seq = seq
            return (ok and frame is not None), self._fit(frame)

        for _ in range(max(0, skip)):
            self.cap.read()
        ok, frame = self.cap.read()
        if (not ok or frame is None) and not self.is_live:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.stab.reset()
            self.zone.transform = None
            ok, frame = self.cap.read()
        return (ok and frame is not None), self._fit(frame)

    def set_zone(self, points, frame_size=None):
        self.stab.reset()
        self.zone.transform = None
        return self.zone.set_zone(points, frame_size=frame_size)

    def clear_zone(self):
        self.zone.clear_zone()
        self.person_states.clear()

    # ---- PER-FRAME PROCESSING PIPELINE ----
    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, FrameStats]:
        stats = FrameStats()
        self.frame_count += 1
        now = time.time()
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Optical flow motion stabilisation
        if self.enable_zone and self.stabilise:
            self.zone.transform = self.stab.update(frame)
        else:
            self.zone.transform = None

        if self.enable_zone and self.zone.has_zone:
            frame = self.zone.draw_zone(frame)

        # YOLOv8 Person Detection and ByteTrack Persistent Tracking
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            verbose=False,
            conf=self.conf,
        )[0]

        boxes, track_ids = [], []
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.int().tolist()
            if results.boxes.id is not None:
                track_ids = results.boxes.id.int().tolist()
            else:
                track_ids = [None] * len(boxes)

        stats.total_people = len(boxes)
        stats.track_ids = [t for t in track_ids if t is not None]

        # ---- BOUNDARY CROSSING DETECTION LOGIC ----
        # Detect outside -> inside transitions
        active_ids_in_zone = []
        crossing_events = []

        for box, tid in zip(boxes, track_ids):
            is_inside = False
            if self.enable_zone and self.zone.has_zone:
                is_inside = self.zone.is_inside(*box, shape=frame.shape)

            if is_inside:
                stats.people_in_zone += 1
                if tid is not None:
                    active_ids_in_zone.append(tid)

            # State transition evaluation
            if tid is not None and self.enable_zone and self.zone.has_zone:
                prev_record = self.person_states.get(tid)
                if prev_record is None:
                    # New tracked person
                    if is_inside:
                        # Person appeared or crossed inside
                        self.person_states[tid] = {"state": "inside", "last_alert": now, "last_seen": now}
                        crossing_events.append(tid)
                    else:
                        self.person_states[tid] = {"state": "outside", "last_alert": 0.0, "last_seen": now}
                else:
                    prev_state = prev_record["state"]
                    prev_record["last_seen"] = now

                    if prev_state == "outside" and is_inside:
                        # OUTSIDE TO INSIDE CROSSING DETECTED!
                        if (now - prev_record.get("last_alert", 0.0)) >= self.alert_cooldown:
                            crossing_events.append(tid)
                            prev_record["last_alert"] = now
                        prev_record["state"] = "inside"
                    elif prev_state == "inside" and not is_inside:
                        # Person stepped outside
                        prev_record["state"] = "outside"

            # Draw person bounding box and tracking chip
            colour = COLOR_RED if is_inside else COLOR_GREEN
            thickness = 3 if is_inside else 2
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), colour, thickness)
            draw_person_chip(frame, box, tid, is_inside)

        # Draw boundary outline
        if self.enable_zone and self.zone.has_zone:
            self.zone.draw_outline(frame)

        # Clean up stale track IDs from history (older than 15 seconds)
        for dead_id in [k for k, v in self.person_states.items() if now - v.get("last_seen", 0) > 15.0]:
            self.person_states.pop(dead_id, None)

        # ---- DBSCAN CROWD CLUSTERING & DENSITY ANALYTICS ----
        clusters = {}
        if self.enable_crowd and boxes:
            if self.crowd_mode == "dbscan" and DBSCAN is not None and len(boxes) >= self.crowd_size:
                feats = [
                    [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, max(1.0, float(b[3] - b[1]))]
                    for b in boxes
                ]
                labels = DBSCAN(eps=DBSCAN_EPS, min_samples=self.crowd_size, metric=perspective_distance).fit(feats).labels_
                for label, box in zip(labels, boxes):
                    if label != -1:
                        clusters.setdefault(int(label), []).append(box)
            elif self.crowd_mode == "count" and stats.total_people >= self.crowd_size:
                clusters[0] = boxes

        stats.is_overcrowded = bool(clusters)
        stats.cluster_sizes = [len(v) for v in clusters.values()]

        # Compute Crowd Density Level
        max_cluster_sz = max(stats.cluster_sizes) if stats.cluster_sizes else 0
        if stats.total_people >= 10 or max_cluster_sz >= 6:
            stats.crowd_density_level = "Critical"
            stats.crowd_density_color = "#ef4444"
        elif stats.total_people >= 6 or max_cluster_sz >= 4:
            stats.crowd_density_level = "High"
            stats.crowd_density_color = "#f97316"
        elif stats.total_people >= 3 or max_cluster_sz >= 2:
            stats.crowd_density_level = "Medium"
            stats.crowd_density_color = "#eab308"
        else:
            stats.crowd_density_level = "Low"
            stats.crowd_density_color = "#22c55e"

        # Draw crowd cluster hulls/boxes
        for i, cluster_boxes in enumerate(clusters.values(), 1):
            min_x = min(b[0] for b in cluster_boxes)
            min_y = min(b[1] for b in cluster_boxes)
            max_x = max(b[2] for b in cluster_boxes)
            max_y = max(b[3] for b in cluster_boxes)
            cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), COLOR_ORANGE, 3)
            cv2.putText(
                frame,
                f"CROWD #{i}: {len(cluster_boxes)} P",
                (min_x, max(22, min_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                COLOR_ORANGE,
                2,
                cv2.LINE_AA,
            )

        # ---- INTRUSION ALERT DISPATCH & LOCAL SNAPSHOT ----
        if crossing_events:
            stats.intrusion_alert = True
            stats.new_intrusion_events = crossing_events
            if self.audio:
                self.audio.start_alert()

            for intruder_id in crossing_events:
                # 1. Create a specialized evidence snapshot
                evidence_frame = frame.copy()
                # Stamp intrusion banner at the top
                cv2.rectangle(evidence_frame, (0, 0), (evidence_frame.shape[1], 46), (15, 15, 180), -1)
                cv2.putText(
                    evidence_frame,
                    f"⚠️ RAILWAYGUARD AI - INTRUSION ALERT | PERSON ID: #{intruder_id}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    COLOR_WHITE,
                    2,
                    cv2.LINE_AA,
                )

                # 2. Save snapshot locally to alerts/intrusion/
                snap_filename = f"intrusion_{self.video_name}_ID{intruder_id}_{int(now)}.jpg"
                snap_path = os.path.join(INTRUSION_ALERT_DIR, snap_filename)
                cv2.imwrite(snap_path, evidence_frame)

                # 3. Deliver to Telegram Bot
                tg_sent = self.bot.send_intrusion_alert(
                    evidence_frame,
                    self.video_name,
                    self.camera_id,
                    intruder_id,
                    stats.total_people,
                    time_str,
                )
                stats.telegram_sent |= tg_sent

                # 4. Log to Incident Manager
                if self.incident_mgr:
                    self.incident_mgr.log(
                        incident_type="Intrusion",
                        video_name=self.video_name,
                        camera_id=self.camera_id,
                        track_id=intruder_id,
                        people_count=stats.total_people,
                        in_zone_count=stats.people_in_zone,
                        snapshot_path=snap_path,
                        status="Delivered to Telegram" if tg_sent else "Logged Locally",
                        details=f"Person ID #{intruder_id} crossed boundary into restricted zone.",
                    )
        elif stats.people_in_zone > 0:
            # Person still inside zone (no duplicate Telegram alert, but active status)
            stats.intrusion_alert = True

        # ---- OVERCROWDING ALERT DISPATCH & LOCAL SNAPSHOT ----
        if stats.is_overcrowded:
            if self.crowd_start_time is None:
                self.crowd_start_time = now
            elapsed = now - self.crowd_start_time
            left = self.loiter_seconds - int(elapsed)

            if left > 0:
                stats.crowd_countdown = left
                cv2.putText(
                    frame,
                    f"Crowd Alert Countdown: {left}s",
                    (20, frame.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    COLOR_YELLOW,
                    2,
                    cv2.LINE_AA,
                )
            else:
                stats.crowd_alert = True
                cv2.putText(
                    frame,
                    "CROWD ALERT: THRESHOLD EXCEEDED",
                    (20, frame.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    COLOR_RED,
                    2,
                    cv2.LINE_AA,
                )

                if (now - self.last_crowd_alert_time) >= self.alert_cooldown:
                    self.last_crowd_alert_time = now
                    if self.audio:
                        self.audio.start_alert()

                    # Save snapshot to alerts/overcrowding/
                    c_frame = frame.copy()
                    cv2.rectangle(c_frame, (0, 0), (c_frame.shape[1], 44), (20, 100, 220), -1)
                    cv2.putText(
                        c_frame,
                        f"⚠️ OVERCROWDING ALERT | {stats.crowd_count} CLUSTERS | {stats.total_people} PEOPLE",
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        COLOR_WHITE,
                        2,
                        cv2.LINE_AA,
                    )
                    snap_filename = f"overcrowd_{self.video_name}_{int(now)}.jpg"
                    snap_path = os.path.join(CROWD_ALERT_DIR, snap_filename)
                    cv2.imwrite(snap_path, c_frame)

                    tg_sent = self.bot.send_crowd_alert(
                        c_frame,
                        self.video_name,
                        self.camera_id,
                        stats.total_people,
                        stats.cluster_sizes,
                        time_str,
                    )
                    stats.telegram_sent |= tg_sent

                    if self.incident_mgr:
                        self.incident_mgr.log(
                            incident_type="Overcrowding",
                            video_name=self.video_name,
                            camera_id=self.camera_id,
                            track_id=None,
                            people_count=stats.total_people,
                            in_zone_count=stats.people_in_zone,
                            snapshot_path=snap_path,
                            status="Delivered to Telegram" if tg_sent else "Logged Locally",
                            details=f"Crowd threshold exceeded. {stats.crowd_count} cluster(s) detected.",
                        )
                    self.crowd_start_time = now
        else:
            self.crowd_start_time = None

        # HUD Overlays on video frame
        hud_bg = frame.copy()
        cv2.rectangle(hud_bg, (10, 10), (320, 95), (10, 15, 25), -1)
        cv2.addWeighted(hud_bg, 0.65, frame, 0.35, 0, frame)

        cv2.putText(
            frame,
            f"People Detected: {stats.total_people}",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )
        zone_color = COLOR_RED if stats.people_in_zone > 0 else COLOR_GREEN
        cv2.putText(
            frame,
            f"Inside Zone: {stats.people_in_zone}",
            (18, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            zone_color,
            2,
            cv2.LINE_AA,
        )

        density_bgr = (
            COLOR_GREEN
            if stats.crowd_density_level == "Low"
            else (
                COLOR_YELLOW
                if stats.crowd_density_level == "Medium"
                else (COLOR_ORANGE if stats.crowd_density_level == "High" else COLOR_RED)
            )
        )
        cv2.putText(
            frame,
            f"Density: {stats.crowd_density_level}",
            (18, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            density_bgr,
            2,
            cv2.LINE_AA,
        )

        # Video playback position
        if not self.is_live and self.cap is not None:
            fps = max(1, int(self.cap.get(cv2.CAP_PROP_FPS)))
            stats.duration_sec = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps)
            stats.position_sec = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) / fps)

        # Calculate FPS
        if self._last_frame_time:
            delta = now - self._last_frame_time
            if delta > 0:
                stats.fps = 1.0 / delta
        self._last_frame_time = now

        return frame, stats


# ==============================================================================
# DASHBOARD PREVIEW HELPERS
# ==============================================================================
def grab_preview_frame(source_key, cam_index=0):
    """Grab a single frame for preview or zone drawing."""
    sources = get_sources_dict()
    if source_key not in sources:
        return None
    cfg = sources[source_key]
    is_live = cfg["is_live"]
    src = cam_index if is_live else cfg["path"]

    if not is_live and not os.path.exists(str(src)):
        return None

    cap = open_capture(src, is_live)
    if not cap.isOpened():
        safe_execute(cap.release)
        return None
    try:
        if is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            frame = warm_up(cap)
            return None if is_blank(frame) else frame
        ok, frame = cap.read()
        return frame if (ok and frame is not None) else None
    finally:
        safe_execute(cap.release)


def list_cameras(max_index=4, want_picture=True):
    found = []
    misses = 0
    for i in range(max_index):
        if misses >= 2 and found:
            break
        cap = open_capture(i, is_live=True)
        try:
            if not cap.isOpened():
                misses += 1
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            frame = warm_up(cap, 1.0)
            if frame is None or (want_picture and is_blank(frame)):
                misses += 1
                continue
            found.append(i)
            misses = 0
        finally:
            safe_execute(cap.release)
    return found


def find_camera(max_index=4):
    cams = list_cameras(max_index, want_picture=True)
    if cams:
        return cams[0]
    cams = list_cameras(max_index, want_picture=False)
    return cams[0] if cams else None


if __name__ == "__main__":
    print("Testing Namma Railway SurveillanceEngine...")
    srcs = get_sources_dict()
    print(f"Available sources ({len(srcs)}):", list(srcs.keys()))
    if srcs:
        first_key = list(srcs.keys())[0]
        eng = SurveillanceEngine(first_key)
        eng.bot.enabled = False
        eng.open()
        for _ in range(10):
            ok, fr = eng.read()
            if not ok:
                break
            _, st = eng.process(fr)
            print(f"Processed frame: people={st.total_people}, in_zone={st.people_in_zone}, density={st.crowd_density_level}, fps={st.fps:.1f}")
        eng.release()
        print("SurveillanceEngine test passed!")
