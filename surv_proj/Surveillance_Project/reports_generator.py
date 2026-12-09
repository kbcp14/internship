"""
Namma Railway - Incident History, Analytics & Report Generator.
=============================================================
Manages persistent incident logging, filtering, and export to CSV & PDF.
"""

from __future__ import annotations

import csv
import json
import os
from uuid import uuid4
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import List, Optional

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        HRFlowable,
        Image as RLImage,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


@dataclass
class IncidentRecord:
    id: str
    timestamp: str
    date_str: str
    time_str: str
    incident_type: str        # 'Intrusion' or 'Overcrowding'
    video_name: str
    camera_id: str
    track_id: Optional[int]
    people_count: int
    in_zone_count: int
    snapshot_path: str
    status: str               # 'Sent to Telegram', 'Logged Locally', etc.
    details: str = ""


class IncidentManager:
    """Thread-safe persistent incident manager backed by a JSON store."""

    def __init__(self, storage_dir: str = "reports", json_file: str = "incidents.json"):
        self.storage_dir = storage_dir
        self.file_path = os.path.join(storage_dir, json_file)
        os.makedirs(self.storage_dir, exist_ok=True)
        self._incidents: List[IncidentRecord] = []
        self._load()

    def _load(self):
        self._incidents = []
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        self._incidents.append(IncidentRecord(**item))
            except Exception as e:
                print(f"[IncidentManager] Error loading incidents: {e}")

    def _save(self):
        temporary_path = f"{self.file_path}.tmp"
        try:
            with open(temporary_path, "w", encoding="utf-8") as f:
                json.dump([asdict(r) for r in self._incidents], f, indent=2)
            os.replace(temporary_path, self.file_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    def log(
        self,
        incident_type: str,
        video_name: str,
        camera_id: str,
        track_id: Optional[int],
        people_count: int,
        in_zone_count: int,
        snapshot_path: str,
        status: str = "Logged",
        details: str = "",
        incident_id: Optional[str] = None,
    ) -> IncidentRecord:
        now = datetime.now()
        rec_id = incident_id or f"INC-{uuid4().hex[:12]}"
        rec = IncidentRecord(
            id=rec_id,
            timestamp=now.strftime("%Y-%m-%d %H:%M:%S"),
            date_str=now.strftime("%Y-%m-%d"),
            time_str=now.strftime("%H:%M:%S"),
            incident_type=incident_type,
            video_name=video_name,
            camera_id=camera_id,
            track_id=track_id,
            people_count=people_count,
            in_zone_count=in_zone_count,
            snapshot_path=snapshot_path,
            status=status,
            details=details,
        )
        self._incidents.insert(0, rec)
        try:
            self._save()
        except OSError:
            self._incidents.pop(0)
            raise
        return rec

    def get_all(self) -> List[IncidentRecord]:
        return list(self._incidents)

    def set_status(self, record: IncidentRecord, status: str):
        old_status = record.status
        record.status = status
        try:
            self._save()
        except OSError:
            record.status = old_status
            raise

    def filter_incidents(
        self,
        incident_type: str = "All",
        video_name: str = "All",
        date_filter: Optional[str] = None,
        search_query: str = "",
    ) -> List[IncidentRecord]:
        results = self._incidents
        if incident_type and incident_type != "All":
            results = [r for r in results if r.incident_type.lower() == incident_type.lower()]
        if video_name and video_name != "All":
            results = [r for r in results if r.video_name.lower() == video_name.lower()]
        if date_filter and date_filter != "All":
            results = [r for r in results if r.date_str == date_filter]
        if search_query:
            q = search_query.lower()
            results = [
                r for r in results
                if (q in r.id.lower() or q in r.video_name.lower()
                    or q in str(r.track_id) or q in r.details.lower())
            ]
        return results

    def clear_all(self):
        self._incidents = []
        self._save()

    def export_csv_string(self, incidents: Optional[List[IncidentRecord]] = None) -> str:
        records = incidents if incidents is not None else self._incidents
        import io
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "Incident ID", "Timestamp", "Date", "Time", "Type",
            "Video / Camera", "Camera ID", "Person Tracking ID",
            "People Detected", "Inside Zone", "Status", "Details", "Snapshot File"
        ])
        for r in records:
            writer.writerow([
                r.id, r.timestamp, r.date_str, r.time_str, r.incident_type,
                r.video_name, r.camera_id, r.track_id if r.track_id is not None else "N/A",
                r.people_count, r.in_zone_count, r.status, r.details,
                os.path.basename(r.snapshot_path) if r.snapshot_path else "None"
            ])
        return output.getvalue()

    def export_pdf_file(
        self,
        output_path: str,
        incidents: Optional[List[IncidentRecord]] = None,
        station_name: str = "Namma Railway Station",
    ) -> bool:
        if not HAS_REPORTLAB:
            return False

        records = incidents if incidents is not None else self._incidents
        try:
            doc = SimpleDocTemplate(
                output_path,
                pagesize=letter,
                leftMargin=36,
                rightMargin=36,
                topMargin=36,
                bottomMargin=36,
            )
            styles = getSampleStyleSheet()
            
            # Custom styles
            title_style = ParagraphStyle(
                "TitleStyle",
                parent=styles["Heading1"],
                fontName="Helvetica-Bold",
                fontSize=20,
                leading=24,
                textColor=colors.HexColor("#0f172a"),
            )
            subtitle_style = ParagraphStyle(
                "SubTitleStyle",
                parent=styles["Normal"],
                fontName="Helvetica",
                fontSize=10,
                leading=14,
                textColor=colors.HexColor("#475569"),
            )
            cell_style = ParagraphStyle(
                "CellStyle",
                parent=styles["Normal"],
                fontName="Helvetica",
                fontSize=8,
                leading=10,
                textColor=colors.HexColor("#1e293b"),
            )
            header_cell_style = ParagraphStyle(
                "HeaderCellStyle",
                parent=styles["Normal"],
                fontName="Helvetica-Bold",
                fontSize=8.5,
                leading=11,
                textColor=colors.white,
            )

            story = []

            # Document Header
            story.append(Paragraph("<b>NAMMA RAILWAY</b> - SECURITY INCIDENT REPORT", title_style))
            story.append(Paragraph(
                f"Facility: <b>{station_name}</b> &nbsp;|&nbsp; "
                f"System: <b>RailwayGuard AI Surveillance Suite</b> &nbsp;|&nbsp; "
                f"Generated: <b>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</b>",
                subtitle_style
            ))
            story.append(Spacer(1, 10))
            story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#0ea5e9"), spaceBefore=5, spaceAfter=15))

            # Summary Metrics Table
            total_incidents = len(records)
            intrusion_count = sum(1 for r in records if r.incident_type == "Intrusion")
            crowd_count = sum(1 for r in records if r.incident_type == "Overcrowding")

            summary_data = [
                ["Total Incidents Logged", "Restricted Boundary Intrusions", "Overcrowd Warning Events"],
                [str(total_incidents), str(intrusion_count), str(crowd_count)]
            ]
            summary_table = Table(summary_data, colWidths=[2.3 * inch, 2.7 * inch, 2.5 * inch])
            summary_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 14),
                ("TEXTCOLOR", (0, 1), (0, 1), colors.HexColor("#0284c7")),
                ("TEXTCOLOR", (1, 1), (1, 1), colors.HexColor("#dc2626")),
                ("TEXTCOLOR", (2, 1), (2, 1), colors.HexColor("#ea580c")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(summary_table)
            story.append(Spacer(1, 15))

            # Incident Log Table
            story.append(Paragraph("<b>INCIDENT AUDIT LOG</b>", ParagraphStyle(
                "SectionHead", fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=colors.HexColor("#0f172a")
            )))
            story.append(Spacer(1, 6))

            headers = ["ID", "Time", "Type", "Video / Camera", "Person ID", "Crowd", "Status"]
            table_data = [[Paragraph(h, header_cell_style) for h in headers]]

            for r in records[:50]:  # Up to 50 in tabular summary
                badge_color = "#dc2626" if r.incident_type == "Intrusion" else "#ea580c"
                type_p = Paragraph(f"<font color='{badge_color}'><b>{r.incident_type.upper()}</b></font>", cell_style)
                tid_p = Paragraph(f"ID #{r.track_id}" if r.track_id is not None else "—", cell_style)
                table_data.append([
                    Paragraph(r.id, cell_style),
                    Paragraph(f"{r.time_str}<br/><font color='#64748b' size='6'>{r.date_str}</font>", cell_style),
                    type_p,
                    Paragraph(f"<b>{r.video_name}</b>", cell_style),
                    tid_p,
                    Paragraph(f"{r.people_count} pers.", cell_style),
                    Paragraph(r.status, cell_style),
                ])

            if len(records) == 0:
                table_data.append([Paragraph("No incidents recorded.", cell_style)] * 7)

            col_widths = [0.8 * inch, 0.9 * inch, 1.1 * inch, 2.1 * inch, 0.9 * inch, 0.7 * inch, 1.0 * inch]
            incidents_table = Table(table_data, colWidths=col_widths, repeatRows=1)
            incidents_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(incidents_table)
            story.append(Spacer(1, 20))

            # Recent Incident Snapshots (Visual Evidence section)
            snapshots_with_imgs = [r for r in records if r.snapshot_path and os.path.exists(r.snapshot_path)][:4]
            if snapshots_with_imgs:
                story.append(Paragraph("<b>SURVEILLANCE EVIDENCE SNAPSHOTS</b>", ParagraphStyle(
                    "SnapHead", fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=colors.HexColor("#0f172a")
                )))
                story.append(Spacer(1, 6))

                snap_cells = []
                for sn in snapshots_with_imgs:
                    try:
                        img = RLImage(sn.snapshot_path, width=3.3 * inch, height=1.9 * inch)
                        caption = Paragraph(
                            f"<b>{sn.id}</b> - {sn.incident_type} | {sn.video_name}<br/>"
                            f"<font color='#64748b'>{sn.timestamp} | Person ID: {sn.track_id or 'N/A'}</font>",
                            cell_style,
                        )
                        snap_cells.append([img, caption])
                    except Exception as e:
                        print(f"Could not load image {sn.snapshot_path}: {e}")

                # Arrange in 2x2 grid if we have pairs
                if len(snap_cells) >= 2:
                    rows = []
                    for i in range(0, len(snap_cells), 2):
                        pair = snap_cells[i:i+2]
                        if len(pair) == 2:
                            rows.append([pair[0][0], pair[1][0]])
                            rows.append([pair[0][1], pair[1][1]])
                        else:
                            rows.append([pair[0][0], ""])
                            rows.append([pair[0][1], ""])
                    img_table = Table(rows, colWidths=[3.6 * inch, 3.6 * inch])
                    img_table.setStyle(TableStyle([
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]))
                    story.append(img_table)

            doc.build(story)
            return True
        except Exception as e:
            print(f"[IncidentManager] Error exporting PDF: {e}")
            import traceback
            traceback.print_exc()
            return False
