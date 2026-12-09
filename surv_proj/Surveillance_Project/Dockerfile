FROM python:3.10-slim

# Note: Webcam sources are not accessible inside a standard container;
# only video file sources (e.g., test_video.mp4, crowd_video.mp4) will work.

WORKDIR /app

# Install system libraries required by OpenCV
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the image small (upgrade pip for wheel metadata compatibility)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining Python dependencies (with opencv-python-headless, avoiding ultralytics pulling opencv-python)
COPY requirements-docker.txt .
RUN grep -v '^ultralytics' requirements-docker.txt > /tmp/req-base.txt && \
    pip install --no-cache-dir --retries 10 --resume-retries 5 -r /tmp/req-base.txt \
        matplotlib pyyaml scipy tqdm psutil ultralytics-thop && \
    pip install --no-cache-dir --retries 10 --resume-retries 5 --no-deps "ultralytics>=8.1" && \
    rm -f /tmp/req-base.txt

# Copy application code, zone configs, audio alert, and test videos
COPY app.py main_with_crowd.py reports_generator.py ./
COPY zone_*.json ./
COPY zone_config/ ./zone_config/
COPY .streamlit/ ./.streamlit/
COPY alert.mp3 ./
COPY test_video.mp4 crowd_video.mp4 ./

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
