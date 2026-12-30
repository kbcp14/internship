# RailwayGuard — Railway Station Surveillance & Command Centre

AI-powered railway surveillance system built with **YOLOv8**, **OpenCV**, and **Streamlit** for real-time CCTV intrusion detection, crowd overcrowding analytics, incident evidence logging, and automated alerting.

## Key Features

- **Real-Time Intrusion & Crowd Detection**: Uses YOLOv8 (`yolov8n.pt` / `yolov8m.pt`) with configurable polygon zones (`zone_config/`) to detect restricted-zone intrusions and platform overcrowding.
- **Interactive Command Dashboard**: Streamlit web UI (`app.py`) with bundled or uploaded video feeds (**Video Library**), live annotated frames, and people counts.
- **Incident History & Evidence**: Stores incident logs (`incidents.json`) and snapshots in persistent storage with **Incident History** browsing.
- **Analytics & Reporting**: Export incident summaries and evidence as **CSV** and **PDF** reports (**Analytics and Reports**).
- **Telegram & Audio Alerts**: Optional Telegram bot notifications (`TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`) and local audio alerts (`alert.mp3`).
- **Microservice Architecture**: Split into three services via Docker Compose — `dashboard`, `detection`, and `incidents`.

## Repository Structure

```text
.
├── run.bat                          # Windows launcher for the Streamlit app
└── surv_proj/
    └── Surveillance_Project/
        ├── app.py                   # Streamlit dashboard UI
        ├── detection_service.py     # YOLOv8 detection API service
        ├── incidents_service.py     # Incident logging & Telegram alert service
        ├── reports_generator.py     # CSV / PDF report generation
        ├── service_clients.py       # Internal service HTTP clients
        ├── docker-compose.yml       # Multi-service Docker setup
        ├── Dockerfile               # Multi-target container build
        ├── requirements.txt         # Python dependencies
        ├── railway_videos/          # Bundled sample CCTV videos
        ├── zone_config/             # Per-video zone polygon configurations
        ├── models/                  # YOLOv8 model weights
        └── reports/                 # Generated incident logs, evidence, and PDFs
```

## Quick Start

### Option 1: Docker Compose (Recommended)

1. Navigate to the project directory:
   ```bash
   cd surv_proj/Surveillance_Project
   ```
2. Build and start all services:
   ```bash
   docker compose up --build -d
   docker compose ps
   ```
3. Open the dashboard at [http://127.0.0.1:8501](http://127.0.0.1:8501).

> **Note:** For detailed Docker notes (port binding, persistent volumes, webcam passthrough), see [surv_proj/Surveillance_Project/README.md](surv_proj/Surveillance_Project/README.md).

### Option 2: Local Python (Windows)

1. Install dependencies:
   ```bash
   cd surv_proj/Surveillance_Project
   pip install -r requirements.txt
   ```
2. Run using the root launcher:
   ```bat
   run.bat
   ```
   Or start Streamlit directly from `surv_proj/Surveillance_Project`:
   ```bash
   streamlit run app.py
   ```

## Configuration

Create a `.env` file in `surv_proj/Surveillance_Project/` (see `.env.example`) to configure optional settings:

| Variable | Default | Description |
| --- | --- | --- |
| `RAILWAYGUARD_BIND_ADDRESS` | `127.0.0.1` | Host IP for the dashboard port (`8501`) |
| `RAILWAYGUARD_TIMEZONE` | `UTC` | Time zone for dashboard and incident timestamps |
| `TELEGRAM_TOKEN` | _(empty)_ | Telegram Bot API token for alert notifications |
| `TELEGRAM_CHAT_ID` | _(empty)_ | Target Telegram chat ID for alerts |

If you update `TELEGRAM_TOKEN` or `TELEGRAM_CHAT_ID` while using Docker Compose, recreate the `incidents` service:
```bash
docker compose up -d --force-recreate incidents
```
