"""HTTP clients used by the dashboard and detection service."""

import base64
import os
from uuid import uuid4

import cv2
import numpy as np
import requests


class ServiceError(RuntimeError):
    pass


def call(url, method, path, *, timeout=10, **kwargs):
    try:
        result = requests.request(method, f"{url}{path}", timeout=timeout, **kwargs)
        result.raise_for_status()
        return result
    except requests.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail")
        except ValueError:
            detail = None
        raise ServiceError(str(detail or f"Service returned HTTP {exc.response.status_code}")) from exc
    except requests.RequestException as exc:
        raise ServiceError(f"Could not reach {url}") from exc


def encode_frame(frame):
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("Could not encode frame")
    return base64.b64encode(jpeg.tobytes()).decode("ascii")


def decode_frame(jpeg):
    return cv2.imdecode(np.frombuffer(base64.b64decode(jpeg, validate=True), np.uint8), cv2.IMREAD_COLOR)


class IncidentsClient:
    def __init__(self):
        self.url = os.environ["INCIDENTS_URL"]

    def get_all(self):
        return self.filter_incidents()

    def filter_incidents(self, **filters):
        from reports_generator import IncidentRecord

        response = call(self.url, "GET", "/incidents", params=filters)
        return [IncidentRecord(**item) for item in response.json()]

    def snapshot(self, incident):
        if not incident.snapshot_path:
            return None
        try:
            return call(self.url, "GET", f"/incidents/{incident.id}/snapshot").content
        except ServiceError as exc:
            if isinstance(exc.__cause__, requests.HTTPError) and exc.__cause__.response.status_code == 404:
                return None
            raise

    def export_csv_string(self):
        return call(self.url, "GET", "/reports/csv").text

    def export_pdf(self):
        return call(self.url, "POST", "/reports/pdf", timeout=30).content

    def telegram_status(self):
        return call(self.url, "GET", "/telegram").json()

    def check_connection(self):
        result = call(self.url, "POST", "/telegram/test").json()
        return result["ok"], result["message"]

    def record(self, frame, incident, cluster_sizes, timestamp, telegram_enabled):
        payload = dict(
            incident, event_id=uuid4().hex, snapshot=encode_frame(frame),
            cluster_sizes=cluster_sizes, timestamp=timestamp, telegram_enabled=telegram_enabled,
        )
        # Retrying the same event ID cannot insert a second incident.
        try:
            response = call(self.url, "POST", "/incidents", json=payload)
        except ServiceError:
            response = call(self.url, "POST", "/incidents", json=payload)
        return response.json()["telegram_queued"]


class DetectionJob:
    def __init__(self, settings):
        self.url = os.environ["DETECTION_URL"]
        self.settings = settings
        self.id = None

    def open(self):
        if self.id is None:
            self.id = call(self.url, "POST", "/jobs", json=self.settings).json()["id"]

    def next_frame(self):
        return call(self.url, "POST", f"/jobs/{self.id}/frames", timeout=90).json()

    def release(self):
        if self.id is not None:
            call(self.url, "DELETE", f"/jobs/{self.id}")
            self.id = None

    def restart(self):
        self.release()
