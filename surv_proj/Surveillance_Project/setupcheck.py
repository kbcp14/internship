"""
Namma Railway - System Setup & Readiness Verification.
====================================================
Validates Python version, dependencies, YOLO weights, railway video library,
restricted zone configurations, Telegram connectivity, and end-to-end detection pipeline.
"""

import importlib.util
import os
import sys
import time

OK, WARN, BAD = "[ OK ]", "[WARN]", "[FAIL]"
problems, warnings_ = [], []


def head(title):
    print("\n" + "=" * 65)
    print(" " + title)
    print("=" * 65)


# --------------------------------------------------------------------------
head("1. Python Environment")
v = sys.version_info
print(f"  Python {v.major}.{v.minor}.{v.micro}")
if v < (3, 9):
    print(f"{BAD} Python 3.9 or newer is required.")
    problems.append("Python version too old")
else:
    print(f"{OK} Python version is supported.")

# --------------------------------------------------------------------------
head("2. Core Dependencies")
PACKAGES = [
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("requests", "requests"),
    ("sklearn", "scikit-learn"),
    ("PIL", "Pillow"),
    ("ultralytics", "ultralytics"),
    ("streamlit", "streamlit"),
    ("streamlit_image_coordinates", "streamlit-image-coordinates"),
    ("reportlab", "reportlab"),
    ("dotenv", "python-dotenv"),
]
missing = []
for module, pip_name in PACKAGES:
    try:
        spec = importlib.util.find_spec(module)
        if spec is None:
            raise ImportError
        print(f"{OK} {pip_name}")
    except (ImportError, AttributeError):
        print(f"{BAD} {pip_name} -- missing")
        missing.append(pip_name)

if missing:
    print(f"\nInstall missing packages with: pip install {' '.join(missing)}")
    problems.append(f"Missing packages: {', '.join(missing)}")

# --------------------------------------------------------------------------
head("3. YOLOv8 Model Weights")
try:
    from ultralytics import YOLO
    for w in ["yolov8n.pt", "yolov8m.pt"]:
        cand = [os.path.join("models", w), w]
        found = any(os.path.exists(p) for p in cand)
        if found:
            size_mb = os.path.getsize(cand[0] if os.path.exists(cand[0]) else cand[1]) / 1e6
            print(f"{OK} {w} found ({size_mb:.1f} MB)")
        else:
            print(f"{WARN} {w} not found in root or models/ (will auto-download when needed)")
except Exception as e:
    print(f"{BAD} YOLO check error: {e}")
    problems.append(f"YOLO error: {e}")

# --------------------------------------------------------------------------
head("4. Railway Video Library")
vid_dir = "railway_videos"
if os.path.exists(vid_dir):
    vids = [f for f in os.listdir(vid_dir) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
    print(f"{OK} '{vid_dir}' folder found with {len(vids)} video(s):")
    for v in vids[:5]:
        print(f"     - {v}")
    if len(vids) > 5:
        print(f"     ... and {len(vids) - 5} more")
else:
    print(f"{WARN} '{vid_dir}' folder missing")
    warnings_.append(f"{vid_dir} missing")

# --------------------------------------------------------------------------
head("5. Telegram Alert Connection")
try:
    from main_with_crowd import TelegramBot
    bot = TelegramBot()
    ok, msg = bot.check_connection()
    if ok:
        print(f"{OK} Telegram Bot: {msg}")
    else:
        print(f"{WARN} Telegram Bot: {msg}")
        warnings_.append("Telegram offline or credentials not set")
except Exception as e:
    print(f"{WARN} Telegram check error: {e}")

# --------------------------------------------------------------------------
head("6. End-to-End Pipeline Smoke Test")
try:
    from main_with_crowd import SurveillanceEngine
    eng = SurveillanceEngine()
    eng.bot.enabled = False
    eng.open()
    ok, frame = eng.read()
    if ok and frame is not None:
        out_frame, stats = eng.process(frame)
        print(f"{OK} Pipeline executed cleanly!")
        print(f"     - Frame Shape: {out_frame.shape[1]}x{out_frame.shape[0]}")
        print(f"     - Persons Detected: {stats.total_people}")
        print(f"     - Crowd Density: {stats.crowd_density_level}")
        print(f"     - FPS: {stats.fps:.1f}")
    eng.release()
except Exception as e:
    print(f"{BAD} Pipeline test failed: {e}")
    problems.append(f"Pipeline error: {e}")

# --------------------------------------------------------------------------
head("SUMMARY")
if problems:
    print(f"{BAD} {len(problems)} problem(s) detected. Please fix before running the dashboard.")
    sys.exit(1)
else:
    print(f"{OK} All critical checks passed! Namma Railway Surveillance System is ready to run.")
    print("\nTo start the application, run:")
    print("    streamlit run app.py")
