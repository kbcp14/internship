"""Run RailwayGuard video processing jobs, one frame per dashboard request."""

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal
from uuid import uuid4

import cv2
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from main_with_crowd import MODELS_DIR, YOLO, SurveillanceEngine, get_sources_dict
from service_clients import IncidentsClient, encode_frame


class JobSettings(BaseModel):
    source_key: str
    model_name: Literal["yolov8n.pt", "yolov8m.pt"] = "yolov8n.pt"
    cam_index: int = Field(default=0, ge=0)
    crowd_size: int = Field(default=3, ge=2, le=12)
    loiter_seconds: int = Field(default=3, ge=0, le=10)
    conf: float = Field(default=0.20, gt=0, le=1)
    alert_cooldown: float = Field(default=5, ge=1, le=60)
    telegram_enabled: bool = True
    loop: bool = False


@dataclass
class Job:
    engine: SurveillanceEngine
    loop: bool
    lock: Lock = field(default_factory=Lock)
    updated_at: float = field(default_factory=monotonic)
    status: str = "ready"
    frames_processed: int = 0
    position: int = 0
    total_frames: int = 0

    def progress(self):
        return {
            "status": self.status,
            "frames_processed": self.frames_processed,
            "frame_number": self.position,
            "total_frames": self.total_frames,
            "progress": min(self.position / self.total_frames, 1) if self.total_frames else None,
        }


jobs: dict[str, Job] = {}
jobs_lock = Lock()
incidents = IncidentsClient()


def expire_jobs(max_idle_seconds: int):
    with jobs_lock:
        for job_id, job in list(jobs.items()):
            if monotonic() - job.updated_at > max_idle_seconds and job.lock.acquire(blocking=False):
                try:
                    job.engine.release()
                    del jobs[job_id]
                finally:
                    job.lock.release()


@asynccontextmanager
async def lifespan(_app):
    async def reap():
        while True:
            await asyncio.sleep(60)
            await asyncio.to_thread(expire_jobs, 30 * 60)

    task = asyncio.create_task(reap())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        expire_jobs(0)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/jobs", status_code=201)
def create_job(settings: JobSettings):
    if settings.source_key not in get_sources_dict():
        raise HTTPException(404, "Video source not found")
    weights = Path(MODELS_DIR) / settings.model_name
    if YOLO is None or not weights.is_file():
        raise HTTPException(503, "Selected model is unavailable")

    def record(frame, incident, cluster_sizes, timestamp):
        return incidents.record(frame, incident, cluster_sizes, timestamp, settings.telegram_enabled)

    with jobs_lock:
        if len(jobs) >= 4:
            raise HTTPException(503, "All detection job slots are in use")
        engine = SurveillanceEngine(
            **settings.model_dump(exclude={"model_name", "telegram_enabled", "loop"}),
            incident_handler=record,
        )
        engine.cfg["model"] = settings.model_name
        job_id = uuid4().hex
        jobs[job_id] = Job(engine, settings.loop)
    return {"id": job_id, "status": "ready"}


def find_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Detection job not found")
        job.updated_at = monotonic()
        return job


@app.get("/jobs/{job_id}")
def get_progress(job_id: str):
    job = find_job(job_id)
    with job.lock:
        return job.progress()


@app.post("/jobs/{job_id}/frames")
def next_frame(job_id: str):
    job = find_job(job_id)
    with job.lock:
        if job.status in {"completed", "stopped", "failed"}:
            return dict(job.progress(), frame=None, stats=None)
        engine = job.engine
        try:
            engine.open()
            if not engine.is_live:
                job.total_frames = int(engine.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, frame = engine.read(loop=job.loop)
            if not ok:
                if engine.is_live:
                    return dict(job.progress(), frame=None, stats=None)
                engine.release()
                job.status = "completed" if job.frames_processed else "failed"
                if not job.frames_processed:
                    raise ValueError("Could not read any video frames")
                return dict(job.progress(), frame=None, stats=None)
            frame, stats = engine.process(frame)
            job.status = "running"
            job.frames_processed += 1
            job.position = int(engine.cap.get(cv2.CAP_PROP_POS_FRAMES)) if not engine.is_live else job.frames_processed
            return dict(job.progress(), frame=encode_frame(frame), stats=asdict(stats))
        except Exception as exc:
            engine.release()
            job.status = "failed"
            raise HTTPException(500, f"Video processing failed: {exc}") from exc


@app.delete("/jobs/{job_id}", status_code=204)
def stop_job(job_id: str):
    with jobs_lock:
        job = jobs.pop(job_id, None)
    if job is not None:
        with job.lock:
            job.status = "stopped"
            job.engine.release()
