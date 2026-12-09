"""Own incident history, evidence, reports and Telegram dispatch."""

from dataclasses import asdict
import json
from pathlib import Path, PureWindowsPath
from shutil import copy2
from threading import Lock
from typing import Literal

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from main_with_crowd import REPORTS_DIR, TelegramBot
from reports_generator import IncidentManager, IncidentRecord
from service_clients import decode_frame

app = FastAPI()
storage = Path(REPORTS_DIR)
evidence = storage / "evidence"
evidence.mkdir(exist_ok=True)


def import_legacy_history():
    """Seed a new volume from the previous standalone application's history."""
    target = storage / "incidents.json"
    legacy = Path("/legacy")
    if target.exists() or not (legacy / "reports" / "incidents.json").is_file():
        return
    with (legacy / "reports" / "incidents.json").open(encoding="utf-8") as source:
        records = [IncidentRecord(**item) for item in json.load(source)]
    for record in records:
        category = "intrusion" if record.incident_type == "Intrusion" else "overcrowding"
        snapshot = legacy / "alerts" / category / PureWindowsPath(record.snapshot_path).name
        record.snapshot_path = ""
        if snapshot.is_file():
            destination = evidence / snapshot.name
            copy2(snapshot, destination)
            record.snapshot_path = str(destination)
    for report in (legacy / "reports").iterdir():
        if report.is_file() and report.suffix.lower() in {".csv", ".pdf"}:
            copy2(report, storage / report.name)
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps([asdict(record) for record in records], indent=2), encoding="utf-8")
    temporary.replace(target)


import_legacy_history()
manager = IncidentManager(str(storage))
bot = TelegramBot()
store_lock = Lock()


class Event(BaseModel):
    event_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    incident_type: Literal["Intrusion", "Overcrowding"]
    video_name: str
    camera_id: str
    track_id: int | None
    people_count: int
    in_zone_count: int
    details: str
    snapshot: str = Field(max_length=8_000_000)
    cluster_sizes: list[int]
    timestamp: str
    telegram_enabled: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/incidents")
def list_incidents(incident_type: str = "All", video_name: str = "All",
                   date_filter: str | None = None, search_query: str = ""):
    with store_lock:
        return [
            asdict(record) for record in
            manager.filter_incidents(incident_type, video_name, date_filter, search_query)
        ]


@app.post("/incidents", status_code=201)
def create_incident(event: Event):
    record_id = f"INC-{event.event_id}"
    with store_lock:
        for record in manager.get_all():
            if record.id == record_id:
                return dict(asdict(record), telegram_queued=record.status == "Queued for Telegram")
        try:
            frame = decode_frame(event.snapshot)
        except (ValueError, cv2.error):
            raise HTTPException(422, "Invalid evidence image")
        snapshot = evidence / f"{record_id}.jpg"
        if frame is None or not cv2.imwrite(str(snapshot), frame):
            raise HTTPException(422, "Could not store evidence image")
        record = manager.log(
            event.incident_type, event.video_name, event.camera_id, event.track_id,
            event.people_count, event.in_zone_count, str(snapshot), "Logged Locally",
            event.details, incident_id=record_id,
        )
        queued = False
        if event.telegram_enabled:
            if event.incident_type == "Intrusion":
                queued = bot.send_intrusion_alert(
                    frame, event.video_name, event.camera_id, event.track_id,
                    event.people_count, event.timestamp,
                )
            else:
                queued = bot.send_crowd_alert(
                    frame, event.video_name, event.camera_id, event.people_count,
                    event.cluster_sizes, event.timestamp,
                )
        if queued:
            manager.set_status(record, "Queued for Telegram")
        return dict(asdict(record), telegram_queued=queued)


@app.get("/incidents/{incident_id}/snapshot")
def snapshot(incident_id: str):
    with store_lock:
        for record in manager.get_all():
            if record.id == incident_id and record.snapshot_path and Path(record.snapshot_path).is_file():
                return FileResponse(record.snapshot_path, media_type="image/jpeg")
    raise HTTPException(404, "Evidence image not found")


@app.get("/reports/csv")
def csv_report():
    with store_lock:
        report = manager.export_csv_string().encode("utf-8")
        temporary = storage / "Latest_Incident_Report.csv.tmp"
        temporary.write_bytes(report)
        temporary.replace(storage / "Latest_Incident_Report.csv")
        return Response(report, media_type="text/csv")


@app.post("/reports/pdf")
def pdf_report():
    with store_lock:
        temporary = storage / "Latest_Incident_Report.pdf.tmp"
        if not manager.export_pdf_file(str(temporary)):
            raise HTTPException(500, "Could not generate incident PDF")
        report = temporary.read_bytes()
        temporary.replace(storage / "Latest_Incident_Report.pdf")
        return Response(report, media_type="application/pdf")


@app.get("/telegram")
def telegram_status():
    return {"configured": bot.enabled, "connected": bot.is_connected}


@app.post("/telegram/test")
def telegram_test():
    ok, message = bot.check_connection()
    return {"ok": ok, "message": message}
