"""
Namma Railway - AI-Powered Railway Station Surveillance and Crowd Monitoring System
===================================================================================
Professional Railway Station Security & Command Centre Dashboard.

Features:
- Railway Video Library with dynamic 60+ video detection & direct upload
- AI Person Detection & ByteTrack tracking (YOLOv8)
- Custom Polygon Restricted Boundary with Outside-to-Inside crossing detection
- Telegram Image Alerts with rich formatted captions
- Perspective-Aware DBSCAN Crowd Analytics (Low, Medium, High, Critical)
- Searchable Incident History with CSV & PDF report exports
- Dark Navy & Teal Railway Command Centre theme
"""

from __future__ import annotations

import base64
import glob
import html
import io
import json
import os
import time
from datetime import datetime
from typing import Optional
import textwrap

def clean_html(text: str) -> str:
    """Strips leading whitespace on every single line of HTML so Streamlit Markdown NEVER treats it as an indented code block."""
    return "\n".join(line.strip() for line in text.strip().splitlines())

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_CLICK = True
except Exception:
    HAS_CLICK = False

import main_with_crowd as core
from service_clients import DetectionJob, IncidentsClient, ServiceError
from main_with_crowd import (
    AudioManager,
    FrameStats,
    IncidentManager,
    SurveillanceEngine,
    TelegramBot,
    ZoneManager,
    find_camera,
    get_sources_dict,
    get_video_metadata,
    grab_preview_frame,
    is_blank,
    list_cameras,
    safe_execute,
    scan_railway_videos,
    source_labels,
)

REMOTE_DETECTION = bool(os.getenv("DETECTION_URL"))
REMOTE_INCIDENTS = bool(os.getenv("INCIDENTS_URL"))

def safe_execute(func, *args, **kwargs):
    """Safely execute a function and swallow errors."""
    try:
        return func(*args, **kwargs)
    except Exception:
        return None

# ==============================================================================
# STREAMLIT PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Namma Railway | AI Railway Station Surveillance",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure dark theme config file
def _ensure_config_toml():
    path = os.path.join(".streamlit", "config.toml")
    if not os.path.exists(path):
        try:
            os.makedirs(".streamlit", exist_ok=True)
            with open(path, "w") as f:
                f.write("""[theme]
base = "dark"
primaryColor = "#0ea5e9"
backgroundColor = "#070d19"
secondaryBackgroundColor = "#0d1527"
textColor = "#f8fafc"
[server]
runOnSave = true
[browser]
gatherUsageStats = false
""")
        except Exception:
            pass

_ensure_config_toml()

# ==============================================================================
# COMMAND CENTRE STYLING (Dark Navy, Teal, Glassmorphism)
# ==============================================================================
THEME_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
  --bg-deep: #050a14;
  --bg-panel: rgba(13, 21, 39, 0.88);
  --bg-card: rgba(18, 30, 56, 0.75);
  --teal-glow: #0ea5e9;
  --teal-accent: #14b8a6;
  --amber-alert: #f59e0b;
  --red-alert: #ef4444;
  --green-ok: #22c55e;
  --border-line: rgba(14, 165, 233, 0.22);
  --border-active: rgba(20, 184, 166, 0.55);
  --text-main: #f8fafc;
  --text-muted: #94a3b8;
}

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
}
[data-testid="stHeader"] {
  background: transparent;
  height: 0;
}

.stApp {
  background: radial-gradient(circle at 50% 0%, #0d1e3a 0%, #060c18 55%, #03060d 100%);
  color: var(--text-main);
  font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
}
.block-container {
  padding-top: 0.9rem;
  padding-bottom: 2.5rem;
  max-width: 1560px;
}

/* Header Bar */
.railway-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.85rem 1.35rem;
  margin-bottom: 1rem;
  background: linear-gradient(135deg, rgba(14, 26, 48, 0.95), rgba(9, 15, 28, 0.90));
  border: 1px solid var(--border-line);
  border-left: 5px solid var(--teal-glow);
  border-radius: 14px;
  box-shadow: 0 10px 32px rgba(0, 0, 0, 0.55);
}
.railway-hdr-l {
  display: flex;
  align-items: center;
  gap: 1rem;
}
.railway-hdr-title {
  font-size: 1.65rem;
  font-weight: 800;
  letter-spacing: 0.08em;
  line-height: 1.1;
  background: linear-gradient(90deg, #ffffff 15%, #38bdf8 65%, #2dd4bf 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.railway-hdr-sub {
  font-size: 0.72rem;
  letter-spacing: 0.22em;
  color: var(--text-muted);
  text-transform: uppercase;
  margin-top: 3px;
  font-weight: 600;
}
.railway-hdr-r {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  flex-wrap: wrap;
  justify-content: flex-end;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.38rem 0.78rem;
  border-radius: 999px;
  background: rgba(7, 16, 31, 0.85);
  border: 1px solid var(--border-line);
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  color: var(--text-muted);
  white-space: nowrap;
}
.status-pill.mono {
  font-family: 'JetBrains Mono', monospace;
  color: #bae6fd;
}
.live-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  display: inline-block;
}
.live-dot.ok {
  background: var(--green-ok);
  box-shadow: 0 0 8px var(--green-ok);
  animation: pulse-dot 2s infinite;
}
.live-dot.hot {
  background: var(--red-alert);
  box-shadow: 0 0 12px var(--red-alert);
  animation: pulse-dot 0.8s infinite;
}
.live-dot.warn {
  background: var(--amber-alert);
  box-shadow: 0 0 8px var(--amber-alert);
}
@keyframes pulse-dot {
  0% { transform: scale(0.95); opacity: 0.8; }
  50% { transform: scale(1.15); opacity: 1; }
  100% { transform: scale(0.95); opacity: 0.8; }
}

/* Sidebar styling */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #091122 0%, #060b17 100%);
  border-right: 1px solid var(--border-line);
}
[data-testid="stSidebar"] .block-container {
  padding-top: 1.1rem;
}
.side-brand {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.8rem 0.9rem;
  margin-bottom: 1.1rem;
  border: 1px solid var(--border-line);
  border-radius: 12px;
  background: rgba(14, 23, 44, 0.75);
}
.side-brand-title {
  font-size: 0.92rem;
  font-weight: 800;
  letter-spacing: 0.12em;
  color: #f0fdf4;
}
.side-brand-sub {
  font-size: 0.65rem;
  letter-spacing: 0.16em;
  color: var(--text-muted);
  text-transform: uppercase;
}
.nav-heading {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.20em;
  text-transform: uppercase;
  color: var(--teal-glow);
  margin: 1.2rem 0 0.5rem;
  padding-left: 0.5rem;
  border-left: 3px solid var(--teal-glow);
}

/* KPI Cards */
.kpi-container {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0.85rem;
  margin-bottom: 1.1rem;
}
.kpi-card {
  position: relative;
  background: linear-gradient(145deg, rgba(14, 24, 46, 0.90), rgba(9, 16, 32, 0.85));
  border: 1px solid var(--border-line);
  border-radius: 13px;
  padding: 0.9rem 1.1rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.40);
  overflow: hidden;
}
.kpi-card::before {
  content: "";
  position: absolute;
  top: 0; left: 0; bottom: 0; width: 4px;
  background: var(--card-accent, #0ea5e9);
}
.kpi-card.hot {
  border-color: rgba(239, 68, 68, 0.6);
  box-shadow: 0 0 20px rgba(239, 68, 68, 0.22);
}
.kpi-label {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--text-muted);
  display: flex;
  align-items: center;
  gap: 0.45rem;
}
.kpi-value {
  font-family: 'JetBrains Mono', monospace;
  font-size: 2.1rem;
  font-weight: 800;
  line-height: 1.15;
  color: #ffffff;
  margin-top: 0.25rem;
}
.kpi-sub {
  font-size: 0.70rem;
  color: var(--text-muted);
  margin-top: 0.15rem;
}

/* Banner */
.surv-banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.8rem;
  padding: 0.8rem 1.2rem;
  border-radius: 12px;
  margin-bottom: 1rem;
  font-weight: 700;
  font-size: 0.88rem;
  border: 1px solid var(--border-line);
  background: rgba(10, 18, 35, 0.88);
}
.surv-banner.ok {
  border-color: rgba(34, 197, 94, 0.45);
  color: #86efac;
  background: rgba(6, 26, 17, 0.80);
}
.surv-banner.warn {
  border-color: rgba(245, 158, 11, 0.55);
  color: #fde68a;
  background: rgba(36, 25, 4, 0.82);
}
.surv-banner.bad {
  border-color: rgba(239, 68, 68, 0.65);
  color: #fca5a5;
  background: rgba(45, 10, 18, 0.88);
  animation: alarm-glow 1.5s infinite;
}
@keyframes alarm-glow {
  0%, 100% { box-shadow: 0 0 0 rgba(239, 68, 68, 0); }
  50% { box-shadow: 0 0 25px rgba(239, 68, 68, 0.35); }
}

/* Video Player Panel */
.video-frame-container {
  border: 1px solid var(--border-line);
  border-radius: 14px;
  overflow: hidden;
  background: #03060c;
  box-shadow: 0 16px 40px rgba(0, 0, 0, 0.65);
}
.video-panel-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.65rem 1.1rem;
  background: linear-gradient(90deg, rgba(18, 28, 50, 0.95), rgba(11, 19, 36, 0.92));
  border-bottom: 1px solid var(--border-line);
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.video-display-img {
  width: 100%;
  display: block;
  border-radius: 0 0 14px 14px;
}

/* Button & Controls */
.stButton > button {
  border-radius: 10px;
  font-weight: 700;
  font-size: 0.82rem;
  letter-spacing: 0.05em;
  padding: 0.55rem 0.9rem;
  border: 1px solid var(--border-line);
  background: linear-gradient(155deg, rgba(22, 34, 58, 0.95), rgba(14, 22, 40, 0.95));
  color: var(--text-main);
  transition: all 0.15s ease;
}
.stButton > button:hover {
  border-color: var(--teal-glow);
  box-shadow: 0 6px 18px rgba(14, 165, 233, 0.25);
  transform: translateY(-1px);
}
.btn-play button {
  background: linear-gradient(155deg, #059669, #047857) !important;
  border-color: #34d399 !important;
  color: #ffffff !important;
}
.btn-stop button {
  background: linear-gradient(155deg, #dc2626, #b91c1c) !important;
  border-color: #f87171 !important;
  color: #ffffff !important;
}
.btn-pause button {
  background: linear-gradient(155deg, #d97706, #b45309) !important;
  border-color: #fbbf24 !important;
  color: #ffffff !important;
}

/* Custom cards */
.railway-card {
  background: var(--bg-card);
  border: 1px solid var(--border-line);
  border-radius: 12px;
  padding: 1.1rem;
  margin-bottom: 1rem;
}
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)

# Logo SVG
RAILWAY_LOGO = """
<svg width="44" height="44" viewBox="0 0 64 64" fill="none">
  <defs>
    <linearGradient id="shield_grad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#38bdf8"/>
      <stop offset="1" stop-color="#0284c7"/>
    </linearGradient>
    <linearGradient id="train_grad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#f8fafc"/>
      <stop offset="1" stop-color="#94a3b8"/>
    </linearGradient>
  </defs>
  <path d="M32 3 L57 12 V32 C57 46 46 56 32 61 C18 56 7 46 7 32 V12 Z"
        fill="rgba(11, 20, 38, 0.92)" stroke="url(#shield_grad)" stroke-width="2.5"/>
  <path d="M20 50 L28 36 M44 50 L36 36" stroke="#38bdf8" stroke-width="2" stroke-linecap="round"/>
  <path d="M23 46 L41 46 M26 41 L38 41" stroke="#0284c7" stroke-width="2"/>
  <rect x="21" y="16" width="22" height="18" rx="4" fill="rgba(14, 165, 233, 0.25)" stroke="#38bdf8" stroke-width="2"/>
  <rect x="25" y="19" width="14" height="6" rx="1.5" fill="#e0f2fe"/>
  <circle cx="26" cy="29" r="2" fill="#38bdf8"/>
  <circle cx="38" cy="29" r="2" fill="#38bdf8"/>
  <circle cx="32" cy="28" r="1.5" fill="#ef4444"/>
</svg>
"""

# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================
DEFAULTS = {
    "nav_page": "Dashboard",
    "running": False,
    "paused": False,
    "drawing": False,
    "engine": None,
    "engine_sig": None,
    "bot": None,
    "incident_mgr": None,
    "selected_source": None,
    "last_sound": 0.0,
    "zone_pts": [],
    "last_click": None,
    "started_at": None,
    "cam_index": 0,
    "cams": None,
    "model_name": "yolov8m.pt" if REMOTE_DETECTION or os.path.exists("models/yolov8m.pt") or os.path.exists("yolov8m.pt") else "yolov8n.pt",
    "conf_thresh": 0.20,
    "loiter_seconds": 3,
    "alert_cooldown": 5.0,
    "crowd_size_thresh": 3,
    "audio_enabled": True,
    "telegram_enabled": True,
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# Model Loader with caching
@st.cache_resource(show_spinner="Loading YOLOv8 Detection & Tracking Weights…")
def load_yolo_model(weights_name: str):
    if core.YOLO is None:
        raise RuntimeError("ultralytics not installed - pip install ultralytics")
    cand = [os.path.join(core.MODELS_DIR, weights_name), weights_name, "yolov8n.pt"]
    for p in cand:
        if os.path.exists(p):
            return core.YOLO(p)
    return core.YOLO("yolov8n.pt")


def get_incident_manager() -> IncidentManager | IncidentsClient:
    if st.session_state.incident_mgr is None:
        st.session_state.incident_mgr = IncidentsClient() if REMOTE_INCIDENTS else IncidentManager(storage_dir="reports")
    return st.session_state.incident_mgr


def get_telegram_bot() -> TelegramBot:
    if st.session_state.bot is None:
        st.session_state.bot = TelegramBot()
    return st.session_state.bot


@st.cache_data(ttl=5, show_spinner=False)
def get_remote_telegram_status():
    try:
        return IncidentsClient().telegram_status()
    except ServiceError:
        return {"configured": False, "connected": False}


@st.cache_resource(show_spinner=False)
def get_audio_manager() -> AudioManager:
    return AudioManager("alert.mp3")


def release_capture():
    eng = st.session_state.get("engine")
    if eng is not None:
        try:
            eng.release()
        except ServiceError as exc:
            st.warning(f"Could not stop detection: {exc}")
        finally:
            st.session_state.engine = None


# ==============================================================================
# BROWSER AUDIO ALARM PLAYER
# ==============================================================================
@st.cache_data(show_spinner=False)
def _alert_b64():
    try:
        if os.path.exists("alert.mp3"):
            return base64.b64encode(open("alert.mp3", "rb").read()).decode()
    except Exception:
        pass
    return None


def trigger_siren(slot):
    if not st.session_state.audio_enabled:
        return
    now = time.time()
    if now - st.session_state.last_sound < 4.0:
        return
    st.session_state.last_sound = now

    b64 = _alert_b64()
    if b64:
        markup = f"""
        <audio id="railway-alarm" autoplay>
          <source src="data:audio/mpeg;base64,{b64}" type="audio/mpeg">
        </audio>
        <script>
          const snd = document.getElementById("railway-alarm");
          if(snd){{ snd.volume = 1.0; snd.play().catch(function(){{}}); }}
        </script>
        """
    else:
        markup = """
        <script>
          try {
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'sawtooth'; osc.frequency.value = 880;
            gain.gain.setValueAtTime(0.2, ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.8);
            osc.connect(gain); gain.connect(ctx.destination);
            osc.start(); osc.stop(ctx.currentTime + 0.8);
          } catch(e) {}
        </script>
        """
    try:
        slot.empty()
        with slot:
            components.html(markup, height=0)
    except Exception:
        pass


# ==============================================================================
# TOP BAR / HEADER
# ==============================================================================
def render_header(slot, stats: Optional[FrameStats] = None, source_label: str = ""):
    running = st.session_state.running and not st.session_state.paused
    paused = st.session_state.running and st.session_state.paused
    if REMOTE_INCIDENTS:
        telegram = get_remote_telegram_status()
        telegram_connected = telegram["connected"] and st.session_state.telegram_enabled
    else:
        bot = get_telegram_bot()
        telegram_connected = bot.enabled and bot.is_connected

    if stats and stats.intrusion_alert:
        dot_cls, status_txt = "hot", "INTRUSION ALERT"
    elif stats and stats.crowd_alert:
        dot_cls, status_txt = "hot", "CROWD ALERT"
    elif paused:
        dot_cls, status_txt = "warn", "PAUSED"
    elif running:
        dot_cls, status_txt = "ok", "MONITORING ACTIVE"
    else:
        dot_cls, status_txt = "warn", "SYSTEM STANDBY"

    tg_pill = (
        f'<div class="status-pill"><i class="live-dot ok"></i>TG CONNECTED</div>'
        if telegram_connected
        else f'<div class="status-pill"><i class="live-dot warn"></i>TG STANDBY</div>'
    )

    uptime = ""
    if st.session_state.running and st.session_state.started_at:
        elapsed = int(time.time() - st.session_state.started_at)
        uptime = f'<div class="status-pill mono">⏱ {elapsed // 3600:02d}:{(elapsed % 3600) // 60:02d}:{elapsed % 60:02d}</div>'

    clock_pill = f'<div class="status-pill mono">🕒 {time.strftime("%d %b %Y · %H:%M:%S")}</div>'
    feed_pill = f'<div class="status-pill">📹 {html.escape(source_label[:28])}</div>' if source_label else ""

    slot.markdown(
        clean_html(f"""
        <div class="railway-hdr">
          <div class="railway-hdr-l">
            {RAILWAY_LOGO}
            <div>
              <div class="railway-hdr-title">NAMMA RAILWAY</div>
              <div class="railway-hdr-sub">AI-Powered Railway Station Surveillance and Crowd Monitoring System</div>
            </div>
          </div>
          <div class="railway-hdr-r">
            <div class="status-pill"><i class="live-dot {dot_cls}"></i>{status_txt}</div>
            {feed_pill}
            {tg_pill}
            {uptime}
            {clock_pill}
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )


# ==============================================================================
# SIDEBAR
# ==============================================================================
def render_sidebar():
    st.sidebar.markdown(
        clean_html(f"""
        <div class="side-brand">
          {RAILWAY_LOGO.replace('width="44" height="44"', 'width="34" height="34"')}
          <div>
            <div class="side-brand-title">NAMMA RAILWAY</div>
            <div class="side-brand-sub">Security Command Centre</div>
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="nav-heading">NAVIGATION</div>', unsafe_allow_html=True)
    PAGES = [
        "Dashboard",
        "Video Library",
        "Live Monitoring",
        "Crowd Detection",
        "Restricted Zone",
        "Incident History",
        "Analytics and Reports",
        "Settings",
    ]
    cur_nav = st.session_state.get("nav_page", "Dashboard")
    current_page = st.sidebar.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(cur_nav) if cur_nav in PAGES else 0,
        label_visibility="collapsed",
    )
    if current_page != cur_nav:
        st.session_state["nav_page"] = current_page
        st.rerun()

    # Active Surveillance Feed Selector
    st.sidebar.markdown('<div class="nav-heading">ACTIVE CAMERA FEED</div>', unsafe_allow_html=True)
    sources = get_sources_dict()
    label_to_key = {v["label"]: k for k, v in sources.items()}
    labels_list = list(label_to_key.keys())

    if not labels_list:
        st.sidebar.warning("No video feeds available in railway_videos/")
        return "live_cam", "Live Railway CCTV"

    default_idx = 0
    cur_source = st.session_state.get("selected_source")
    if cur_source in sources:
        cur_label = sources[cur_source]["label"]
        if cur_label in labels_list:
            default_idx = labels_list.index(cur_label)

    chosen_label = st.sidebar.selectbox("Select Video Feed", labels_list, index=default_idx, label_visibility="collapsed")
    chosen_key = label_to_key[chosen_label]

    if st.session_state.get("selected_source") != chosen_key:
        release_capture()
        st.session_state["selected_source"] = chosen_key
        st.session_state["engine"] = None
        st.session_state["running"] = False
        st.session_state["paused"] = False

    # Quick Control Buttons in Sidebar
    st.sidebar.markdown('<div class="nav-heading">SYSTEM CONTROLS</div>', unsafe_allow_html=True)
    c1, c2 = st.sidebar.columns(2)
    with c1:
        if st.button("▶ START", use_container_width=True, type="primary"):
            st.session_state.running = True
            st.session_state.paused = False
            st.session_state.drawing = False
            st.session_state.started_at = time.time()
            st.rerun()
    with c2:
        if st.button("■ STOP", use_container_width=True):
            st.session_state.running = False
            st.session_state.paused = False
            release_capture()
            st.rerun()

    c3, c4 = st.sidebar.columns(2)
    with c3:
        p_label = "▶ RESUME" if st.session_state.paused else "⏸ PAUSE"
        if st.button(p_label, use_container_width=True):
            if st.session_state.running:
                st.session_state.paused = not st.session_state.paused
                st.rerun()
    with c4:
        if st.button("🔄 RESTART", use_container_width=True):
            if REMOTE_DETECTION:
                release_capture()
            elif st.session_state.engine is not None:
                st.session_state.engine.restart()
            st.session_state.running = True
            st.session_state.paused = False
            st.rerun()

    st.sidebar.divider()
    # Boundary Button
    if st.sidebar.button("🚧 DRAW RESTRICTED BOUNDARY", use_container_width=True):
        release_capture()
        st.session_state.running = False
        st.session_state.drawing = True
        st.session_state.nav_page = "Restricted Zone"
        st.rerun()

    return chosen_key, chosen_label


# ==============================================================================
# ENGINE CREATION
# ==============================================================================
def get_active_engine(source_key: str) -> SurveillanceEngine | DetectionJob:
    sig = (source_key, st.session_state.cam_index, st.session_state.model_name)
    settings = dict(
        source_key=source_key, cam_index=st.session_state.cam_index,
        crowd_size=int(st.session_state.crowd_size_thresh),
        loiter_seconds=int(st.session_state.loiter_seconds),
        conf=float(st.session_state.conf_thresh),
        alert_cooldown=float(st.session_state.alert_cooldown),
    )
    if REMOTE_DETECTION:
        settings.update(model_name=st.session_state.model_name, loop=True,
                        telegram_enabled=bool(st.session_state.telegram_enabled))
        if st.session_state.engine is None or st.session_state.engine_sig != settings:
            release_capture()
            st.session_state.engine = DetectionJob(settings)
            st.session_state.engine_sig = settings
        return st.session_state.engine

    eng = st.session_state.engine
    if eng is None or st.session_state.engine_sig != sig:
        if eng is not None:
            eng.release()
        model_obj = load_yolo_model(st.session_state.model_name)
        eng = SurveillanceEngine(
            **settings,
            model=model_obj,
            bot=get_telegram_bot(),
            incident_mgr=get_incident_manager(),
        )
        st.session_state.engine = eng
        st.session_state.engine_sig = sig

    eng.crowd_size = int(st.session_state.crowd_size_thresh)
    eng.loiter_seconds = int(st.session_state.loiter_seconds)
    eng.conf = float(st.session_state.conf_thresh)
    eng.alert_cooldown = float(st.session_state.alert_cooldown)
    eng.bot.enabled = bool(st.session_state.telegram_enabled)
    eng.audio = get_audio_manager() if st.session_state.audio_enabled else None
    return eng


# Render frame image via Base64 data URI to avoid Streamlit MediaStore eviction
def display_frame(slot, frame: np.ndarray, quality: int = 80):
    try:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            b64 = base64.b64encode(buf.tobytes()).decode()
            display_jpeg(slot, b64)
            return
    except Exception:
        pass
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    slot.image(rgb, use_column_width=True)


def display_jpeg(slot, jpeg):
    slot.markdown(f'<img class="video-display-img" src="data:image/jpeg;base64,{jpeg}">', unsafe_allow_html=True)


# ==============================================================================
# PAGE 1: DASHBOARD (MAIN COMMAND CENTRE)
# ==============================================================================
def render_dashboard_page(source_key: str, source_label: str, hdr_slot):
    sources = get_sources_dict()
    cfg = sources[source_key]

    # Overview KPI Cards
    kpi_slot = st.empty()
    banner_slot = st.empty()

    # Video Panel
    vhead_slot = st.empty()
    vfeed_slot = st.empty()
    ctrl_slot = st.empty()
    siren_slot = st.empty()

    total_videos = len([s for s in sources.values() if not s["is_live"]])
    inc_mgr = get_incident_manager()
    total_intrusions = len([i for i in inc_mgr.get_all() if i.incident_type == "Intrusion"])

    def update_kpis(stats: Optional[FrameStats]):
        tp = stats.total_people if stats else 0
        iz = stats.people_in_zone if stats else 0
        density = stats.crowd_density_level if stats else "Low"
        d_color = stats.crowd_density_color if stats else "#22c55e"

        kpi_slot.markdown(
            clean_html(f"""
            <div class="kpi-container">
              <div class="kpi-card" style="--card-accent:#0ea5e9;">
                <div class="kpi-label">👥 People Detected</div>
                <div class="kpi-value">{tp}</div>
                <div class="kpi-sub">On active platform frame</div>
              </div>
              <div class="kpi-card {'hot' if iz > 0 else ''}" style="--card-accent:#ef4444;">
                <div class="kpi-label">🚷 In Restricted Zone</div>
                <div class="kpi-value" style="color:{'#f87171' if iz > 0 else '#ffffff'};">{iz}</div>
                <div class="kpi-sub">Boundary status</div>
              </div>
              <div class="kpi-card" style="--card-accent:{d_color};">
                <div class="kpi-label">📊 Crowd Density</div>
                <div class="kpi-value" style="color:{d_color};">{density}</div>
                <div class="kpi-sub">DBSCAN Clustering level</div>
              </div>
              <div class="kpi-card" style="--card-accent:#f59e0b;">
                <div class="kpi-label">🚨 Total Intrusions</div>
                <div class="kpi-value">{total_intrusions}</div>
                <div class="kpi-sub">Logged security events</div>
              </div>
              <div class="kpi-card" style="--card-accent:#14b8a6;">
                <div class="kpi-label">🎬 Video Library</div>
                <div class="kpi-value">{total_videos}</div>
                <div class="kpi-sub">Railway Station Videos</div>
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    def update_banner(stats: Optional[FrameStats]):
        if stats is None:
            banner_slot.markdown(
                '<div class="surv-banner"><span style="display:flex;align-items:center;gap:0.5rem;"><i class="live-dot warn"></i>SYSTEM READY</span><span>Select a Railway Station video and press ▶ START</span></div>',
                unsafe_allow_html=True,
            )
            return

        if stats.intrusion_alert:
            banner_slot.markdown(
                f'<div class="surv-banner bad"><span style="display:flex;align-items:center;gap:0.5rem;"><i class="live-dot hot"></i>⚠️ INTRUSION DETECTED! Person inside restricted boundary.</span><span>{stats.people_in_zone} Person(s) Detected</span></div>',
                unsafe_allow_html=True,
            )
        elif stats.crowd_alert:
            banner_slot.markdown(
                f'<div class="surv-banner bad"><span style="display:flex;align-items:center;gap:0.5rem;"><i class="live-dot hot"></i>⚠️ HIGH PASSENGER CROWD DETECTED! Loiter threshold exceeded.</span><span>{stats.crowd_count} Cluster(s)</span></div>',
                unsafe_allow_html=True,
            )
        elif stats.is_overcrowded and stats.crowd_countdown:
            banner_slot.markdown(
                f'<div class="surv-banner warn"><span style="display:flex;align-items:center;gap:0.5rem;"><i class="live-dot warn"></i>⏳ CROWD FORMING — Alert triggering in {stats.crowd_countdown}s...</span><span>Density: {stats.crowd_density_level}</span></div>',
                unsafe_allow_html=True,
            )
        else:
            banner_slot.markdown(
                '<div class="surv-banner ok"><span style="display:flex;align-items:center;gap:0.5rem;"><i class="live-dot ok"></i>PLATFORM CLEAR — Restricted boundary secure, normal passenger density.</span><span>All Systems Operational</span></div>',
                unsafe_allow_html=True,
            )

    # Initial Standby rendering
    update_kpis(None)
    update_banner(None)

    vhead_slot.markdown(
        clean_html(f"""
        <div class="video-panel-header">
          <div><i class="live-dot {'ok' if st.session_state.running else 'warn'}"></i>&nbsp; {html.escape(source_label)}</div>
          <div>MODEL: {st.session_state.model_name} &nbsp;|&nbsp; BYTETRACK</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    if not st.session_state.running or st.session_state.paused:
        # Show standby preview frame with boundary
        preview = grab_preview_frame(source_key, st.session_state.cam_index)
        if preview is not None:
            z = ZoneManager(cfg["zone_file"])
            if z.has_zone:
                preview = z.draw_zone(preview)
                preview = z.draw_outline(preview)
            display_frame(vfeed_slot, preview)
        else:
            vfeed_slot.markdown(
                clean_html(f"""
                <div style="padding:4rem 2rem; text-align:center; background:#070d19; border-radius:0 0 14px 14px;">
                  <h3 style="color:#38bdf8; margin-bottom:0.5rem;">CCTV STANDBY — NO SIGNAL</h3>
                  <p style="color:#94a3b8;">Click <b>▶ START</b> above or select another Railway Video from the library.</p>
                </div>
                """),
                unsafe_allow_html=True,
            )
        return

    # RUNNING MONITORING LOOP
    try:
        engine = get_active_engine(source_key)
        engine.open()
    except Exception as exc:
        st.session_state.running = False
        st.error(f"Failed to open video source '{source_label}': {exc}")
        return

    last_ui_update = 0.0

    while st.session_state.running:
        if REMOTE_DETECTION:
            try:
                result = engine.next_frame()
            except ServiceError as exc:
                st.session_state.running = False
                release_capture()
                st.error(str(exc))
                return
            if result["status"] in {"completed", "stopped", "failed"}:
                st.session_state.running = False
                break
            if result["frame"] is None:
                ctrl_slot.caption("Waiting for video frames…")
                time.sleep(0.04)
                continue
            display_jpeg(vfeed_slot, result["frame"])
            stats = FrameStats(**result["stats"])
            if result["progress"] is not None:
                ctrl_slot.progress(result["progress"], text=f'Frame {result["frame_number"]} of {result["total_frames"]}')
        else:
            ok, frame = engine.read()
            if not ok:
                ctrl_slot.caption("Waiting for video frames…")
                time.sleep(0.04)
                continue
            frame, stats = engine.process(frame)
            display_frame(vfeed_slot, frame, quality=75)

        now = time.time()
        if stats.alarm or (now - last_ui_update > 0.35):
            last_ui_update = now
            update_kpis(stats)
            update_banner(stats)
            render_header(hdr_slot, stats, source_label)

        if stats.alarm:
            trigger_siren(siren_slot)

        time.sleep(0.002)

    release_capture()


# ==============================================================================
# PAGE 2: RAILWAY VIDEO LIBRARY
# ==============================================================================
def render_video_library_page():
    st.markdown("### 🎬 Railway Station Video Library")
    st.caption("Manage, preview, and upload railway station CCTV surveillance footage. Auto-detects all MP4, AVI, MOV, and MKV files.")

    sources = get_sources_dict()
    video_sources = {k: v for k, v in sources.items() if not v["is_live"]}

    # Top stats
    c1, c2, c3 = st.columns(3)
    c1.metric("Available Videos", len(video_sources))
    c2.metric("Storage Folder", "railway_videos/")
    c3.metric("Supported Formats", "MP4, AVI, MOV, MKV")

    st.divider()

    # Upload Section
    st.markdown("#### 📤 Upload New Railway Video")
    uploaded_file = st.file_uploader(
        "Upload surveillance clip directly to railway_videos folder",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader",
    )
    if uploaded_file is not None:
        save_dest = os.path.join(core.VIDEO_DIR, os.path.basename(uploaded_file.name))
        if not os.path.exists(save_dest):
            with open(save_dest, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success(f"✅ Video '{uploaded_file.name}' successfully uploaded and indexed into the Video Library!")
            get_sources_dict()  # Refresh
            st.rerun()
        else:
            st.info(f"Video '{uploaded_file.name}' already exists in railway_videos.")

    st.divider()
    st.markdown("#### 📹 Available Surveillance Clips")

    # Search filter
    search_query = st.text_input("🔍 Search videos by name", placeholder="Type video name...")

    cols = st.columns(3)
    idx = 0
    for key, vinfo in video_sources.items():
        fname = vinfo["filename"]
        if search_query and search_query.lower() not in fname.lower():
            continue

        meta = get_video_metadata(vinfo["path"])
        col = cols[idx % 3]
        idx += 1

        with col:
            st.markdown(
                clean_html(f"""
                <div class="railway-card">
                  <h4 style="margin:0 0 0.4rem; color:#38bdf8;">{html.escape(fname)}</h4>
                  <p style="font-size:0.75rem; color:#94a3b8; margin:0 0 0.5rem;">
                    Resolution: <b>{meta['width']}x{meta['height']}</b> &nbsp;|&nbsp;
                    Duration: <b>{meta['duration_sec']}s</b><br/>
                    FPS: <b>{meta['fps']}</b> &nbsp;|&nbsp;
                    Size: <b>{meta['size_mb']} MB</b>
                  </p>
                </div>
                """),
                unsafe_allow_html=True,
            )

            # Preview thumbnail
            prev = grab_preview_frame(key)
            if prev is not None:
                # scale thumbnail
                th = cv2.resize(prev, (320, 180), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(th, cv2.COLOR_BGR2RGB)
                st.image(rgb, use_column_width=True)

            b1, b2 = st.columns(2)
            with b1:
                if st.button("▶ Select & Monitor", key=f"sel_{key}", use_container_width=True):
                    release_capture()
                    st.session_state.selected_source = key
                    st.session_state.nav_page = "Dashboard"
                    st.session_state.running = True
                    st.session_state.paused = False
                    st.rerun()
            with b2:
                if st.button("🚧 Draw Zone", key=f"zone_{key}", use_container_width=True):
                    release_capture()
                    st.session_state.selected_source = key
                    st.session_state.drawing = True
                    st.session_state.nav_page = "Restricted Zone"
                    st.rerun()


# ==============================================================================
# PAGE 3: LIVE MONITORING (FULL HUD VIEW)
# ==============================================================================
def render_live_monitoring_page(source_key: str, source_label: str):
    st.markdown("### 📡 Live CCTV Stream & HUD Telemetry")
    render_dashboard_page(source_key, source_label, st.empty())


# ==============================================================================
# PAGE 4: CROWD DETECTION & ANALYTICS
# ==============================================================================
def render_crowd_detection_page(source_key: str):
    st.markdown("### 👥 Crowd Density & Concourse Analytics")
    st.caption("Perspective-aware DBSCAN clustering calculates passenger density without perspective distortion.")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        '<div class="kpi-card" style="--card-accent:#22c55e;"><div class="kpi-label">🟢 LOW DENSITY</div><div class="kpi-value">0-2</div><div class="kpi-sub">Normal concourse flow</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="kpi-card" style="--card-accent:#eab308;"><div class="kpi-label">🟡 MEDIUM DENSITY</div><div class="kpi-value">3-5</div><div class="kpi-sub">Moderate passenger volume</div></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        '<div class="kpi-card" style="--card-accent:#f97316;"><div class="kpi-label">🟠 HIGH DENSITY</div><div class="kpi-value">6-9</div><div class="kpi-sub">Crowd gathering warning</div></div>',
        unsafe_allow_html=True,
    )
    c4.markdown(
        '<div class="kpi-card" style="--card-accent:#ef4444;"><div class="kpi-label">🔴 CRITICAL DENSITY</div><div class="kpi-value">10+</div><div class="kpi-sub">Urgent stampede risk</div></div>',
        unsafe_allow_html=True,
    )

    st.divider()

    col_l, col_r = st.columns([1, 1])
    with col_l:
        st.markdown("#### ⚙️ Crowd Detection Thresholds")
        st.session_state.crowd_size_thresh = st.slider(
            "Minimum People to form a Crowd Cluster",
            min_value=2,
            max_value=12,
            value=st.session_state.crowd_size_thresh,
        )
        st.session_state.loiter_seconds = st.slider(
            "Loiter / Persistence Duration before Alert (seconds)",
            min_value=1,
            max_value=10,
            value=st.session_state.loiter_seconds,
        )

    with col_r:
        st.markdown("#### 📸 Recent Overcrowding Alerts")
        if REMOTE_INCIDENTS:
            mgr = get_incident_manager()
            records = mgr.filter_incidents(incident_type="Overcrowding")[:4]
            crowd_files = [(image, record.id) for record in records if (image := mgr.snapshot(record))]
        else:
            paths = sorted(glob.glob(os.path.join(core.CROWD_ALERT_DIR, "*.jpg")), key=os.path.getmtime, reverse=True)
            crowd_files = [(path, os.path.basename(path)) for path in paths[:4]]
        if crowd_files:
            g_cols = st.columns(2)
            for i, (image, caption) in enumerate(crowd_files):
                with g_cols[i % 2]:
                    st.image(image, caption=caption, use_column_width=True)
        else:
            st.info("No crowd alerts logged yet.")


# ==============================================================================
# PAGE 5: RESTRICTED ZONE (POLYGON DRAWING)
# ==============================================================================
def render_restricted_zone_page(source_key: str, source_label: str):
    release_capture()
    sources = get_sources_dict()
    cfg = sources[source_key]
    z_mgr = ZoneManager(cfg["zone_file"])

    st.markdown(f"### 🚧 Draw Restricted Boundary — {html.escape(source_label)}")
    st.caption("Click at least 3 points on the video frame to establish a restricted polygon boundary. This zone is automatically saved and reloaded for this video.")

    frame = grab_preview_frame(source_key, st.session_state.cam_index)
    if frame is None:
        st.error(f"Could not load frame from '{source_label}'. Please verify video file exists.")
        return

    frame_h, frame_w = frame.shape[:2]
    disp_w = min(1000, frame_w)

    # Initialize zone points from existing saved zone if not already drawing
    if not st.session_state.zone_pts and z_mgr.has_zone:
        st.session_state.zone_pts = list(z_mgr.points)

    def draw_pts_overlay(bgr_img, pts, target_w):
        img = bgr_img.copy()
        if pts:
            arr = np.array(pts, np.int32)
            if len(pts) >= 3:
                overlay = img.copy()
                cv2.fillPoly(overlay, [arr], (0, 0, 255))
                cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
            cv2.polylines(img, [arr], len(pts) >= 3, (0, 220, 255), 2)
            for i, (px, py) in enumerate(pts, 1):
                cv2.circle(img, (int(px), int(py)), 6, (0, 255, 255), -1)
                cv2.putText(img, str(i), (int(px) + 8, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        h, w = img.shape[:2]
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize(
            (target_w, int(h * target_w / float(w)))
        )

    preview_img = draw_pts_overlay(frame, st.session_state.zone_pts, disp_w)

    if HAS_CLICK:
        coord = streamlit_image_coordinates(preview_img, key=f"zone_click_{source_key}")
        if coord:
            render_w = float(coord.get("width") or disp_w)
            ratio = frame_w / render_w
            pt = [int(round(coord["x"] * ratio)), int(round(coord["y"] * ratio))]
            pt = [max(0, min(frame_w - 1, pt[0])), max(0, min(frame_h - 1, pt[1]))]
            if st.session_state.last_click != pt:
                st.session_state.last_click = pt
                st.session_state.zone_pts.append(pt)
                st.rerun()
    else:
        st.warning("`streamlit-image-coordinates` is required for interactive clicking. Please install it.")

    n_pts = len(st.session_state.zone_pts)
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    with c1:
        if st.button("↩️ Undo Point", disabled=n_pts == 0, use_container_width=True):
            st.session_state.zone_pts.pop()
            st.session_state.last_click = None
            st.rerun()
    with c2:
        if st.button("🧹 Clear All", disabled=n_pts == 0, use_container_width=True):
            st.session_state.zone_pts = []
            st.session_state.last_click = None
            z_mgr.clear_zone()
            st.rerun()
    with c3:
        if st.button("💾 SAVE BOUNDARY", type="primary", disabled=n_pts < 3, use_container_width=True):
            z_mgr.set_zone(st.session_state.zone_pts, frame_size=(frame_w, frame_h))
            if st.session_state.engine is not None:
                st.session_state.engine.set_zone(st.session_state.zone_pts, frame_size=(frame_w, frame_h))
            st.success(f"Restricted zone saved with {n_pts} vertices!")
            time.sleep(0.5)
            st.session_state.drawing = False
            st.session_state.nav_page = "Dashboard"
            st.rerun()
    with c4:
        st.caption(f"Points marked: **{n_pts}** (min 3) &nbsp;|&nbsp; Resolution: **{frame_w}x{frame_h}px**")


# ==============================================================================
# PAGE 6: INCIDENT HISTORY
# ==============================================================================
def render_incident_history_page():
    st.markdown("### 📋 Railway Surveillance Incident History")
    st.caption("Audit log of all detected boundary intrusion events and passenger overcrowding warnings.")

    mgr = get_incident_manager()
    all_incidents = mgr.get_all()

    # Filters row
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        types = ["All", "Intrusion", "Overcrowding"]
        sel_type = st.selectbox("Incident Type", types)
    with f2:
        videos = ["All"] + sorted(list({i.video_name for i in all_incidents if i.video_name}))
        sel_video = st.selectbox("Filter Video", videos)
    with f3:
        dates = ["All"] + sorted(list({i.date_str for i in all_incidents if i.date_str}), reverse=True)
        sel_date = st.selectbox("Filter Date", dates)
    with f4:
        search_txt = st.text_input("Search ID / Keyword", placeholder="Search...")

    filtered = mgr.filter_incidents(
        incident_type=sel_type,
        video_name=sel_video,
        date_filter=sel_date,
        search_query=search_txt,
    )

    st.markdown(f"**Showing {len(filtered)} of {len(all_incidents)} incidents**")

    # Table View
    if filtered:
        rows = []
        for inc in filtered:
            rows.append({
                "Incident ID": inc.id,
                "Time": inc.timestamp,
                "Type": inc.incident_type,
                "Video / Camera": inc.video_name,
                "Person ID": f"#{inc.track_id}" if inc.track_id is not None else "N/A",
                "People Count": inc.people_count,
                "Status": inc.status,
            })
        st.dataframe(rows, use_container_width=True)

        st.divider()
        st.markdown("#### 📸 Incident Visual Evidence Gallery")
        gallery_cols = st.columns(3)
        for i, inc in enumerate(filtered[:12]):
            with gallery_cols[i % 3]:
                if REMOTE_INCIDENTS:
                    image = mgr.snapshot(inc)
                else:
                    image = inc.snapshot_path if os.path.isfile(inc.snapshot_path) else None
                if image:
                    st.image(
                        image,
                        caption=f"{inc.id} | {inc.incident_type} | ID #{inc.track_id or 'N/A'}\n{inc.timestamp}",
                        use_column_width=True,
                    )
    else:
        st.info("No incidents found matching current filter criteria.")


# ==============================================================================
# PAGE 7: ANALYTICS & REPORTS
# ==============================================================================
def render_analytics_reports_page():
    st.markdown("### 📊 Analytics & Security Incident Reports")
    st.caption("Generate and export official railway security incident audits in CSV and PDF formats.")

    mgr = get_incident_manager()
    incidents = mgr.get_all()

    total_inc = len(incidents)
    intrusions = sum(1 for i in incidents if i.incident_type == "Intrusion")
    crowds = sum(1 for i in incidents if i.incident_type == "Overcrowding")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Incidents", total_inc)
    c2.metric("Intrusion Events", intrusions)
    c3.metric("Crowd Warnings", crowds)

    st.divider()
    st.markdown("#### 📥 Export Official Surveillance Reports")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("##### 📄 Export as CSV")
        st.caption("Standard spreadsheet format with all metadata, timestamps, and tracking IDs.")
        csv_data = mgr.export_csv_string()
        st.download_button(
            label="⬇️ Download Incidents CSV",
            data=csv_data,
            file_name=f"Namma_Railway_Incidents_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_b:
        st.markdown("##### 📑 Export as PDF Report")
        st.caption("Publication-grade PDF incident summary with metrics table and embedded evidence snapshots.")
        if st.button("Generate & Download PDF Report", type="primary", use_container_width=True):
            with st.spinner("Generating PDF report..."):
                if REMOTE_INCIDENTS:
                    pdf = mgr.export_pdf()
                else:
                    pdf_path = os.path.join(core.REPORTS_DIR, "Latest_Incident_Report.pdf")
                    pdf = None
                    if mgr.export_pdf_file(pdf_path):
                        with open(pdf_path, "rb") as report:
                            pdf = report.read()
                if pdf:
                    st.download_button(
                        label="⬇️ Click to Download PDF",
                        data=pdf,
                        file_name=f"Namma_Railway_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                else:
                    st.error("Failed to generate PDF. Verify reportlab is installed.")


# ==============================================================================
# PAGE 8: SETTINGS
# ==============================================================================
def render_settings_page():
    st.markdown("### ⚙️ System Settings & AI Configuration")

    st.markdown("#### 🤖 Telegram Bot Configuration")
    if REMOTE_INCIDENTS:
        bot = get_incident_manager()
        configured = get_remote_telegram_status()["configured"]
        st.caption("Telegram credentials configured." if configured else
                   "Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in the host .env, then recreate the incidents service.")
    else:
        bot = get_telegram_bot()
        t1, t2 = st.columns(2)
        with t1:
            new_token = st.text_input("Telegram Bot Token", value=bot.token, type="password")
        with t2:
            new_chat_id = st.text_input("Telegram Chat ID", value=bot.chat_id)
        if st.button("💾 Save Credentials to .env", use_container_width=True):
            bot.update_credentials(new_token, new_chat_id)
            env_path = os.path.join(core.BASE_DIR, ".env")
            try:
                with open(env_path, "w", encoding="utf-8") as f:
                    f.write(f"TELEGRAM_TOKEN={new_token}\nTELEGRAM_CHAT_ID={new_chat_id}\n")
                st.success("Credentials saved to .env file successfully!")
            except OSError as exc:
                st.error(f"Error saving .env: {exc}")

    if st.button("🔌 Test Telegram Connection", use_container_width=True):
        with st.spinner("Pinging Telegram API..."):
            ok, msg = bot.check_connection()
            get_remote_telegram_status.clear()
            if ok:
                st.success(f"✅ {msg}")
            else:
                st.error(f"❌ {msg}")

    st.divider()
    st.markdown("#### 🧠 AI Model & Detection Sensitivity")
    m1, m2 = st.columns(2)
    with m1:
        models_available = ["yolov8n.pt", "yolov8m.pt"]
        st.session_state.model_name = st.selectbox(
            "YOLOv8 Model Weights",
            models_available,
            index=models_available.index(st.session_state.model_name) if st.session_state.model_name in models_available else 0,
        )
        st.session_state.conf_thresh = st.slider(
            "Person Detection Confidence Threshold",
            0.10, 0.70, float(st.session_state.conf_thresh), 0.05
        )
    with m2:
        st.session_state.alert_cooldown = st.slider(
            "Alert Cooldown (seconds between alerts for same person)",
            1.0, 15.0, float(st.session_state.alert_cooldown), 0.5
        )
        st.session_state.audio_enabled = st.checkbox("Enable Audio Siren Alarms", value=st.session_state.audio_enabled)
        st.session_state.telegram_enabled = st.checkbox("Enable Telegram Image Dispatch", value=st.session_state.telegram_enabled)


# ==============================================================================
# ROUTER
# ==============================================================================
hdr_slot = st.empty()
selected_source_key, selected_source_label = render_sidebar()
render_header(hdr_slot, None, selected_source_label)

nav = st.session_state.get("nav_page", "Dashboard")

try:
    if nav == "Dashboard":
        render_dashboard_page(selected_source_key, selected_source_label, hdr_slot)
    elif nav == "Video Library":
        render_video_library_page()
    elif nav == "Live Monitoring":
        render_live_monitoring_page(selected_source_key, selected_source_label)
    elif nav == "Crowd Detection":
        render_crowd_detection_page(selected_source_key)
    elif nav == "Restricted Zone":
        render_restricted_zone_page(selected_source_key, selected_source_label)
    elif nav == "Incident History":
        render_incident_history_page()
    elif nav == "Analytics and Reports":
        render_analytics_reports_page()
    elif nav == "Settings":
        render_settings_page()
except ServiceError as exc:
    st.error(str(exc))
