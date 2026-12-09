FROM python:3.12-slim AS service
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir fastapi uvicorn opencv-python-headless requests python-dotenv
COPY main_with_crowd.py reports_generator.py ./

FROM service AS incidents
RUN pip install --no-cache-dir reportlab Pillow
COPY incidents_service.py service_clients.py ./
CMD ["uvicorn", "incidents_service:app", "--host", "0.0.0.0", "--port", "8000"]

FROM service AS detection
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir ultralytics scikit-learn
RUN pip install --no-cache-dir --retries 5 lap
ENV YOLO_CONFIG_DIR=/tmp/railwayguard-yolo OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
COPY models/yolov8n.pt models/yolov8m.pt ./models/
COPY detection_service.py service_clients.py ./
CMD ["uvicorn", "detection_service:app", "--host", "0.0.0.0", "--port", "8000"]

FROM service AS dashboard
RUN pip install --no-cache-dir streamlit streamlit-image-coordinates Pillow
COPY app.py service_clients.py alert.mp3 ./
COPY .streamlit/config.toml ./.streamlit/config.toml
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--server.runOnSave=false"]
