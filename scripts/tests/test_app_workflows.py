import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "helmet_app"))

import config  # noqa: E402

_TEMP_DIR = tempfile.TemporaryDirectory()
_ROOT = Path(_TEMP_DIR.name)
_DATA_DIR = _ROOT / "data"
_DATA_DIR.mkdir(parents=True, exist_ok=True)
for _name, _folder in (
    ("DATA_DIR", _DATA_DIR),
    ("VIDEO_DIR", _DATA_DIR / "videos"),
    ("EVIDENCE_DIR", _DATA_DIR / "evidence"),
    ("ANNOTATED_DIR", _DATA_DIR / "annotated"),
    ("REPORT_DIR", _DATA_DIR / "reports"),
    ("CITIZEN_REPORT_DIR", _DATA_DIR / "citizen_reports"),
):
    _path = _folder
    _path.mkdir(parents=True, exist_ok=True)
    setattr(config, _name, _path)

import app as app_module  # noqa: E402
from core import citizen_pipeline, notify, ocr, pipeline, rider_detector, traffic_signal  # noqa: E402


class MemoryStore:
    def __init__(self):
        self.rows = {}
        self.next_id = 1

    def insert(self, collection, document):
        row = dict(document)
        row.setdefault("_id", f"id-{self.next_id}")
        self.next_id += 1
        self.rows.setdefault(collection, {})[row["_id"]] = row
        return dict(row)

    def get(self, collection, row_id):
        row = self.rows.get(collection, {}).get(row_id)
        return dict(row) if row else None

    def update(self, collection, row_id, fields):
        row = self.rows.get(collection, {}).get(row_id)
        if row:
            row.update(fields)

    def find(self, collection, filters=None, sort=None, limit=0):
        filters = filters or {}
        rows = [
            dict(row) for row in self.rows.get(collection, {}).values()
            if all(row.get(key) == value for key, value in filters.items())
        ]
        if sort:
            rows.sort(key=lambda row: row.get(sort[0], 0), reverse=sort[1] == -1)
        return rows[:limit] if limit else rows

    def delete(self, collection, filters):
        rows = self.rows.get(collection, {})
        for row_id in [
            row_id for row_id, row in rows.items()
            if all(row.get(key) == value for key, value in filters.items())
        ]:
            del rows[row_id]


CALIBRATION = {
    "signals": {"straight": [0.0, 0.0, 0.2, 0.2], "left_turn": [0.2, 0.0, 0.4, 0.2]},
    "direction_boundary": [[1.0, 0.0], [1.0, 1.0]],
    "lanes": [
        {"id": "straight_lane_1", "zone": [[0.0, 0.4], [0.24, 0.4], [0.24, 0.9], [0.0, 0.9]], "stop_line": [[0.0, 0.5], [0.24, 0.5]], "approach_point": [0.12, 0.8]},
        {"id": "straight_lane_2", "zone": [[0.25, 0.4], [0.49, 0.4], [0.49, 0.9], [0.25, 0.9]], "stop_line": [[0.25, 0.5], [0.49, 0.5]], "approach_point": [0.37, 0.8]},
        {"id": "motorcycle_lane", "zone": [[0.5, 0.4], [0.74, 0.4], [0.74, 0.9], [0.5, 0.9]], "stop_line": [[0.5, 0.5], [0.74, 0.5]], "approach_point": [0.62, 0.8]},
        {"id": "left_turn_lane", "zone": [[0.75, 0.4], [1.0, 0.4], [1.0, 0.9], [0.75, 0.9]], "stop_line": [[0.75, 0.5], [1.0, 0.5]], "approach_point": [0.87, 0.8]},
    ],
    "exit_zones": {
        "straight": [[0.0, 0.1], [0.7, 0.1], [0.7, 0.3], [0.0, 0.3]],
        "left_turn": [[0.71, 0.1], [1.0, 0.1], [1.0, 0.3], [0.71, 0.3]],
    },
}


class AppWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.store_patch = patch.object(app_module, "store", self.store)
        self.pool = Mock()
        self.pool_patch = patch.object(app_module, "pool", self.pool)
        self.store_patch.start()
        self.pool_patch.start()
        self.addCleanup(self.store_patch.stop)
        self.addCleanup(self.pool_patch.stop)
        self.secret_key_patch = patch.object(config, "SECRET_KEY", "unit-test-secret")
        self.secret_key_patch.start()
        self.addCleanup(self.secret_key_patch.stop)
        self.real_save_uploaded_video = app_module._save_uploaded_video
        self.video_patch = patch.object(
            app_module, "_save_uploaded_video", side_effect=self._save_test_video
        )
        self.video_patch.start()
        self.addCleanup(self.video_patch.stop)
        app_module.app.config["TESTING"] = True
        self.client = app_module.app.test_client()
        with self.client.session_transaction() as session:
            session["role"] = "authority"
            session["username"] = "reviewer"
            session["csrf_token"] = "test-csrf-token"
        original_post = self.client.post

        def post_with_csrf(*args, **kwargs):
            data = kwargs.setdefault("data", {})
            if isinstance(data, dict):
                data.setdefault("_csrf_token", "test-csrf-token")
            return original_post(*args, **kwargs)

        self.client.post = post_with_csrf

        def test_traffic_review_feedback_is_reused_for_the_same_clip(self):
            def reviewed_event(index, time_sec, decision, **extra):
                return {
                    "index": index,
                    "time_sec": time_sec,
                    "vehicle_type": "motorcycle",
                    "violation_type": "red_light_running",
                    "review_status": decision,
                    "reviewer": "local",
                    "reviewed_at": index,
                    "review_history": [{
                        "decision": decision,
                        "reviewer": "local",
                        "reviewed_at": index,
                    }],
                    **extra,
                }

            older = {
                "_id": "older",
                "analysis_type": "red_light",
                "status": "done",
                "traffic_events": [
                    reviewed_event(1, 20.77, "confirmed"),
                    reviewed_event(2, 203.46, "dismissed"),
                    reviewed_event(3, 182.6, "confirmed"),
                    reviewed_event(4, 210.0, "dismissed"),
                ],
            }
            newer = {
                "_id": "newer",
                "analysis_type": "red_light",
                "status": "done",
                "traffic_events": [reviewed_event(
                    1, 20.77, "confirmed",
                    carried_forward_from_analysis_id="older",
                    carried_forward_event_index=1,
                )],
            }
            current = [
                {"index": 1, "time_sec": 20.8, "vehicle_type": "motorcycle",
                 "violation_type": "red_light_running"},
                {"index": 2, "time_sec": 203.46, "vehicle_type": "motorcycle",
                 "violation_type": "red_light_running"},
                {"index": 3, "time_sec": 250.0, "vehicle_type": "motorcycle",
                 "violation_type": "red_light_running"},
            ]

            result = pipeline._carry_forward_traffic_reviews(
                current, [newer, older], "traffic_events", "current",
            )

            self.assertEqual(len(result), 4)
            self.assertEqual(result[0]["review_status"], "confirmed")
            self.assertEqual(result[1]["review_status"], "dismissed")
            self.assertNotIn("review_status", result[2])
            self.assertEqual(result[3]["time_sec"], 182.6)
            self.assertEqual(result[3]["review_status"], "confirmed")
            self.assertEqual(result[3]["carried_forward_from_analysis_id"], "older")
            self.assertNotIn(210.0, [event["time_sec"] for event in result])

    @staticmethod
    def _save_test_video(file_storage, filename):
        path = config.VIDEO_DIR / filename
        file_storage.save(path)
        return path

    def test_citizen_submission_creates_a_linked_helmet_analysis(self):
        response = self.client.post(
            "/citizen-report",
            data={
                "reporter_name": "Nguyen Van A",
                "reporter_phone": "0912345678",
                "reporter_email": "a@example.com",
                "reported_violation_type": "helmet",
                "privacy_consent": "yes",
                "video": (io.BytesIO(b"video"), "evidence.mp4"),
            },
            content_type="multipart/form-data",
        )

        report = self.store.find("citizen_reports")[0]
        analysis = self.store.get("analyses", report["analysis_id"])
        self.assertEqual(response.status_code, 302)
        self.assertEqual(analysis["analysis_type"], "citizen_report")
        self.assertEqual(analysis["source_label"], "Cổng tiếp nhận thông tin người dân")
        self.assertEqual(analysis["citizen_report_id"], report["_id"])
        self.assertTrue(report["citizen_plate_confirmation_required"])
        self.assertTrue(analysis["citizen_plate_confirmation_required"])
        self.assertEqual(analysis["video_id"], report["video_id"])
        self.assertEqual(analysis["model"], config.DETECT_MODE)
        self.assertEqual(analysis["conf"], config.HELMET_DEFAULT_CONF)
        self.assertEqual(analysis["stride"], config.HELMET_DEFAULT_STRIDE)
        self.assertEqual(report["reported_violation_type"], "helmet")
        self.pool.submit.assert_called_once()
        self.assertTrue(report["privacy_consent"])
        self.assertEqual(len(report["access_token_hash"]), 64)

    def test_citizen_intake_offers_helmet_and_marks_weaving_as_in_development(self):
        page = self.client.get("/citizen-report")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b'name="reported_violation_type"', page.data)
        self.assertIn(b'value="helmet">Kh\xc3\xb4ng \xc4\x91\xe1\xbb\x99i m\xc5\xa9 b\xe1\xba\xa3o hi\xe1\xbb\x83m', page.data)
        self.assertIn(b'value="weaving" disabled>', page.data)
        self.assertIn("\u0110i xe l\u1ea1ng l\u00e1ch (\u0111ang ph\u00e1t tri\u1ec3n)".encode(), page.data)

    def test_citizen_intake_rejects_violation_types_still_in_development(self):
        response = self.client.post(
            "/citizen-report",
            data={
                "reporter_name": "Nguyen Van A",
                "reporter_phone": "0912345678",
                "reported_violation_type": "weaving",
                "privacy_consent": "yes",
                "video": (io.BytesIO(b"video"), "evidence.mp4"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("Hiện chỉ tiếp nhận tin báo không đội mũ bảo hiểm.".encode(), response.data)
        self.assertEqual(self.store.find("citizen_reports"), [])
        self.pool.submit.assert_not_called()

    def test_video_upload_form_exposes_helmet_confidence_and_stride_controls(self):
        with patch.object(app_module.detector, "available_models", return_value=[]):
            page = self.client.get("/")

        self.assertEqual(page.status_code, 200)
        self.assertIn("Ensemble YOLO11s + YOLOv8 Cap/Plate".encode(), page.data)
        self.assertNotIn(b'name="model"', page.data)
        self.assertIn(b'name="conf"', page.data)
        self.assertIn(b'name="stride"', page.data)
        self.assertIn(b'value="0.3" selected', page.data)
        self.assertIn(b'value="1" selected', page.data)

    def test_video_upload_uses_selected_helmet_confidence_and_stride(self):
        response = self.client.post(
            "/upload",
            data={
                "video": (io.BytesIO(b"video"), "evidence.mp4"),
                "model": "best",
                "conf": "0.25",
                "stride": "1",
            },
            content_type="multipart/form-data",
        )

        analysis = self.store.find("analyses")[0]
        self.assertEqual(response.status_code, 302)
        self.assertEqual(analysis["model"], config.DETECT_MODE)
        self.assertEqual(analysis["conf"], 0.25)
        self.assertEqual(analysis["stride"], 1)
        self.pool.submit.assert_called_once()

    def test_video_upload_rejects_unbenchmarked_helmet_settings(self):
        response = self.client.post(
            "/upload",
            data={
                "video": (io.BytesIO(b"video"), "evidence.mp4"),
                "conf": "0.99",
                "stride": "1",
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.store.find("analyses"), [])
        self.pool.submit.assert_not_called()

    def test_analyzer_applies_selected_confidence_above_tracking_floor(self):
        detections = [
            {"cls": config.CLS_HELMET, "conf": 0.4, "box": [1, 1, 5, 5]},
        ]
        analyzer = pipeline.Analyzer("analysis-test", "both", 0.8)
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        with patch.object(pipeline.detector, "detect", return_value=detections) as detect:
            result = analyzer.process(frame, 0.0, 0)

        self.assertEqual(result, [])
        self.assertEqual(detect.call_count, 1)
        self.assertIs(detect.call_args.args[0], frame)
        self.assertEqual(detect.call_args.args[1:], ("both", 0.35))

    def test_dashboard_api_refreshes_analysis_status_and_summary_counts(self):
        video = self.store.insert("videos", {"original_name": "helmet.mp4"})
        analysis = self.store.insert("analyses", {
            "video_id": video["_id"],
            "analysis_type": "helmet",
            "status": "processing",
            "progress": 45,
            "created_at": 1,
        })

        pending_response = self.client.get("/api/dashboard")
        self.store.update("analyses", analysis["_id"], {
            "status": "done",
            "progress": 100,
            "violations": 2,
        })
        completed_response = self.client.get("/api/dashboard")

        self.assertEqual(pending_response.status_code, 200)
        self.assertEqual(pending_response.headers["Cache-Control"], "no-store")
        self.assertEqual(
            pending_response.json["stats"]["completed_helmet_analyses"], 0
        )
        self.assertIn("Đang xử lý 45%".encode(), pending_response.json["history_html"].encode())
        self.assertEqual(
            completed_response.json["stats"]["completed_helmet_analyses"], 1
        )
        self.assertIn("Hoàn tất".encode(), completed_response.json["history_html"].encode())

    def test_dashboard_history_shows_officer_review_instead_of_model(self):
        review_states = (
            ("pending", "Chưa xem", None),
            ("approved", "Đã duyệt", "correct"),
            ("approved", "Cần xác nhận biển số", None),
            ("rejected", "Đã bác bỏ", None),
            ("inconclusive", "Đã xem · chưa đủ căn cứ", None),
        )
        for index, (review_status, _, ai_plate_match) in enumerate(review_states):
            video = self.store.insert("videos", {
                "original_name": f"helmet-{index}.mp4",
            })
            analysis = {
                "video_id": video["_id"],
                "analysis_type": "helmet",
                "model": "both",
                "status": "done",
                "review_status": review_status,
                "created_at": index,
            }
            if ai_plate_match:
                analysis["ai_plate_match"] = ai_plate_match
            self.store.insert("analyses", analysis)

        for ai_plate_match in (None, "correct"):
            report = {
                "review_status": "approved",
                "reviewer": "reviewer",
            }
            if ai_plate_match:
                report["ai_plate_match"] = ai_plate_match
            self.store.insert("citizen_reports", report)

        response = self.client.get("/api/dashboard")
        history_html = response.json["history_html"]

        self.assertEqual(response.status_code, 200)
        self.assertIn("Cán bộ xem xét".encode(), history_html.encode())
        self.assertNotIn("<th>Mô hình</th>".encode(), history_html.encode())
        self.assertEqual(
            response.json["stats"]["reviewed_citizen_reports"],
            1,
        )
        self.assertEqual(response.json["stats"]["review_rate"], 50)
        for _, label, _ in review_states:
            self.assertIn(label.encode(), history_html.encode())

    def test_completed_citizen_report_emails_result_to_reporter(self):
        report = self.store.insert("citizen_reports", {
            "reporter_name": "Nguyen Van A",
            "reporter_email": "a@example.com",
            "analysis_id": "analysis-1",
            "ai_verification": {
                "confirmation_message": "Đã hoàn tất phân tích tin báo.",
            },
        })

        with patch.object(notify, "store", self.store), \
                patch.object(notify.config, "AUTO_EMAIL", True), \
                patch.object(notify, "email_configured", return_value=True), \
                patch.object(notify, "send_email") as send_email, \
                patch.object(notify.threading, "Thread") as thread:
            notify.on_citizen_report_done(report["_id"])
            thread.assert_called_once()
            thread.call_args.kwargs["target"]()
            send_email.assert_called_once()
            self.assertEqual(send_email.call_args.args[0], ["a@example.com"])
            self.assertIn(
                "Đã hoàn tất phân tích tin báo.",
                send_email.call_args.args[2],
            )

        notifications = self.store.find("notifications", {"analysis_id": "analysis-1"})
        self.assertEqual([row["kind"] for row in notifications], ["done", "email"])

    def test_citizen_report_waiting_for_plate_confirmation_is_not_notified_to_staff(self):
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "analysis_id": "analysis-waiting-for-plate",
            "citizen_plate_confirmation_required": True,
            "ai_verification": {"plate_detected": "29-X1 123.45"},
        })

        with patch.object(notify, "store", self.store), \
                patch.object(notify.config, "AUTO_EMAIL", False), \
                patch.object(notify, "add_notification") as add_notification:
            notify.on_citizen_report_done(report["_id"])
            add_notification.assert_not_called()
            self.store.update("citizen_reports", report["_id"], {
                "citizen_plate_confirmation": {
                    "status": "correct",
                    "ai_plate": "29-X1 123.45",
                },
            })
            notify.on_citizen_plate_confirmed(report["_id"])

        add_notification.assert_called_once()
        self.assertIn("xác nhận biển số AI đọc đúng", add_notification.call_args.args[1])

    def test_history_shows_source_and_opens_citizen_report_as_authority(self):
        video = self.store.insert("videos", {"original_name": "evidence.mp4"})
        report = self.store.insert("citizen_reports", {"status": "queued"})
        analysis = self.store.insert("analyses", {
            "video_id": video["_id"],
            "citizen_report_id": report["_id"],
            "analysis_type": "citizen_report",
            "source_label": "Cổng tiếp nhận thông tin người dân",
            "status": "queued",
        })
        self.store.update("citizen_reports", report["_id"], {
            "analysis_id": analysis["_id"],
        })

        with patch.object(app_module.detector, "available_models", return_value=[]):
            page = self.client.get("/")
        self.assertIn("Nguồn phân tích".encode(), page.data)
        self.assertIn("Cổng tiếp nhận thông tin người dân".encode(), page.data)
        self.assertIn(b"/analysis/" + analysis["_id"].encode() + b"/delete", page.data)

        response = self.client.get(f"/analysis/{analysis['_id']}")
        self.assertEqual(response.status_code, 302)
        self.assertIn(
            f"/citizen-report/{report['_id']}?view=authority",
            response.headers["Location"],
        )

    def test_legacy_citizen_report_statuses_are_not_rendered_as_current_decisions(self):
        legacy_violation = self.store.insert("citizen_reports", {
            "status": "verified_violation",
            "reporter_name": "Legacy reporter",
        })
        legacy_rejection = self.store.insert("citizen_reports", {
            "status": "rejected_no_violation",
            "reporter_name": "Another legacy reporter",
        })

        page = self.client.get("/citizen-reports")
        violation_detail = self.client.get(
            f"/citizen-report/{legacy_violation['_id']}?view=authority"
        )
        rejection_detail = self.client.get(
            f"/citizen-report/{legacy_rejection['_id']}?view=authority"
        )

        self.assertEqual(page.status_code, 200)
        self.assertIn("Kết quả AI cũ — cần xem lại".encode(), page.data)
        self.assertIn("Kết quả AI cũ — chưa đủ căn cứ".encode(), page.data)
        self.assertNotIn("Kết quả thẩm định".encode(), page.data)
        self.assertIn("Kết quả AI cũ — cần xem lại".encode(), violation_detail.data)
        self.assertIn("Kết quả AI cũ — chưa đủ căn cứ".encode(), rejection_detail.data)

    def test_deleting_citizen_history_keeps_the_citizen_report_and_video(self):
        video_path = config.VIDEO_DIR / "citizen-kept.mp4"
        video_path.write_bytes(b"video")
        video = self.store.insert("videos", {
            "filename": video_path.name,
        })
        report = self.store.insert("citizen_reports", {
            "video_id": video["_id"], "status": "done",
        })
        analysis = self.store.insert("analyses", {
            "video_id": video["_id"], "citizen_report_id": report["_id"],
        })

        response = self.client.post(f"/analysis/{analysis['_id']}/delete")

        self.assertEqual(response.status_code, 302)
        self.assertIsNone(self.store.get("analyses", analysis["_id"]))
        self.assertIsNotNone(self.store.get("citizen_reports", report["_id"]))
        self.assertTrue(video_path.is_file())

    def test_citizen_report_list_shows_delete_action_and_delete_cleans_linked_data(self):
        source_path = config.VIDEO_DIR / "citizen-to-delete.mp4"
        source_path.write_bytes(b"video")
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "video_filename": source_path.name,
            "ai_verification": {
                "evidence_image": f"evidence/reports/id-1/evidence.jpg",
                "annotated_video": "annotated/rep_id-1.mp4",
                "snapshots": [{"image": "evidence/reports/id-1/snap_1.jpg"}],
            },
        })
        video = self.store.insert("videos", {
            "filename": source_path.name,
            "source": "citizen_portal",
        })
        analysis = self.store.insert("analyses", {
            "video_id": video["_id"],
            "citizen_report_id": report["_id"],
            "analysis_type": "citizen_report",
        })
        self.store.update("citizen_reports", report["_id"], {
            "video_id": video["_id"],
            "analysis_id": analysis["_id"],
        })
        self.store.insert("violations", {"analysis_id": analysis["_id"]})
        self.store.insert("notifications", {"analysis_id": analysis["_id"]})

        evidence_dir = config.EVIDENCE_DIR / "reports" / report["_id"]
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "evidence.jpg").write_bytes(b"image")
        (evidence_dir / "snap_1.jpg").write_bytes(b"image")
        annotated_path = config.ANNOTATED_DIR / f"rep_{report['_id']}.mp4"
        annotated_path.write_bytes(b"video")
        raw_path = config.ANNOTATED_DIR / f"rep_{report['_id']}_raw.mp4"
        raw_path.write_bytes(b"video")
        pdf_path = config.REPORT_DIR / f"phieu_phan_tich_tinbao_{report['_id']}.pdf"
        pdf_path.write_bytes(b"pdf")

        page = self.client.get("/citizen-reports")
        response = self.client.post(f"/citizen-report/{report['_id']}/delete")

        self.assertEqual(page.status_code, 200)
        self.assertIn(
            f"/citizen-report/{report['_id']}/delete".encode(), page.data
        )
        self.assertIn(b'name="_csrf_token"', page.data)
        self.assertEqual(response.status_code, 302)
        for collection, row_id in (
            ("citizen_reports", report["_id"]),
            ("analyses", analysis["_id"]),
            ("videos", video["_id"]),
        ):
            self.assertIsNone(self.store.get(collection, row_id))
        self.assertEqual(self.store.find("violations"), [])
        self.assertEqual(self.store.find("notifications"), [])
        self.assertFalse(source_path.exists())
        self.assertFalse(evidence_dir.exists())
        self.assertFalse(annotated_path.exists())
        self.assertFalse(raw_path.exists())
        self.assertFalse(pdf_path.exists())

    def test_citizen_report_cannot_be_deleted_while_processing(self):
        report = self.store.insert("citizen_reports", {"status": "processing"})

        response = self.client.post(f"/citizen-report/{report['_id']}/delete")

        self.assertEqual(response.status_code, 302)
        self.assertIsNotNone(self.store.get("citizen_reports", report["_id"]))

    def test_deleting_citizen_report_preserves_video_used_by_another_analysis(self):
        source_path = config.VIDEO_DIR / "shared-citizen-video.mp4"
        source_path.write_bytes(b"video")
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "video_filename": source_path.name,
        })
        video = self.store.insert("videos", {"filename": source_path.name})
        linked_analysis = self.store.insert("analyses", {
            "video_id": video["_id"],
            "citizen_report_id": report["_id"],
            "analysis_type": "citizen_report",
        })
        other_analysis = self.store.insert("analyses", {
            "video_id": video["_id"],
            "analysis_type": "helmet",
        })
        self.store.update("citizen_reports", report["_id"], {
            "video_id": video["_id"],
            "analysis_id": linked_analysis["_id"],
        })

        response = self.client.post(f"/citizen-report/{report['_id']}/delete")

        self.assertEqual(response.status_code, 302)
        self.assertIsNone(self.store.get("citizen_reports", report["_id"]))
        self.assertIsNone(self.store.get("analyses", linked_analysis["_id"]))
        self.assertIsNotNone(self.store.get("analyses", other_analysis["_id"]))
        self.assertIsNotNone(self.store.get("videos", video["_id"]))
        self.assertTrue(source_path.is_file())

    def test_deleting_stale_history_returns_to_the_history_page(self):
        response = self.client.post("/analysis/already-removed/delete")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers["Location"], "/")

    def test_traffic_history_has_delete_action_and_returns_to_traffic_after_delete(self):
        video = self.store.insert("videos", {"original_name": "traffic.mp4"})
        analysis = self.store.insert("analyses", {
            "video_id": video["_id"],
            "analysis_type": "red_light",
            "source_label": "Test camera",
            "status": "done",
            "created_at": 1,
        })

        page = self.client.get("/traffic")
        response = self.client.post(f"/analysis/{analysis['_id']}/delete")

        self.assertEqual(page.status_code, 200)
        self.assertIn(
            f"/analysis/{analysis['_id']}/delete".encode(), page.data
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers["Location"], "/traffic")
        self.assertIsNone(self.store.get("analyses", analysis["_id"]))

    def test_staff_pages_work_without_login(self):
        anonymous_client = app_module.app.test_client()

        dashboard = anonymous_client.get("/")
        reports = anonymous_client.get("/citizen-reports")

        self.assertEqual(dashboard.status_code, 200)
        self.assertEqual(reports.status_code, 200)
        self.assertIn("Mũ bảo hiểm".encode(), dashboard.data)
        self.assertNotIn("Đăng nhập".encode(), dashboard.data)

    def test_legacy_login_url_redirects_to_dashboard(self):
        anonymous_client = app_module.app.test_client()

        response = anonymous_client.get("/login")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers["Location"], "/")

    def test_post_without_csrf_token_is_rejected(self):
        anonymous_client = app_module.app.test_client()

        response = anonymous_client.post("/citizen-report", data={})

        self.assertEqual(response.status_code, 400)

    def test_public_intake_is_available_without_login(self):
        anonymous_client = app_module.app.test_client()

        response = anonymous_client.get("/citizen-report")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="reportForm"', response.data)

    def test_citizen_report_poll_updates_progress_label(self):
        access_token = "test-report-access-token"
        report = self.store.insert("citizen_reports", {
            "status": "processing",
            "progress": 5,
            "reporter_name": "Test",
            "access_token_hash": app_module._token_digest(access_token),
            "created_at": 1,
        })

        response = self.client.get(
            f"/citizen-report/{report['_id']}?access_token={access_token}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            f"/api/citizen-report/{report['_id']}?access_token={access_token}".encode(),
            response.data,
        )
        self.assertIn(
            b"badge.textContent = `\xc4\x90ang ph\xc3\xa2n t\xc3\xadch ${result.progress || 0}%`;",
            response.data,
        )

    def test_completed_citizen_report_shows_full_annotated_video(self):
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "reporter_name": "Test",
            "created_at": 1,
            "ai_verification": {
                "annotated_video": "annotated/full-report.mp4",
                "duration_sec": 57.32,
            },
        })

        response = self.client.get(
            f"/citizen-report/{report['_id']}?view=authority"
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'class="grid g2 report-review-grid"', response.data)
        self.assertIn("Video đã phân tích — toàn bộ clip".encode(), response.data)
        self.assertIn(
            b'class="report-review-video" controls preload="metadata" '
            b'src="/media/annotated/full-report.mp4"',
            response.data,
        )

    def test_authority_contact_and_decision_controls_are_above_analysis(self):
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "review_status": "pending",
            "reporter_name": "Test",
            "reported_violation_type": "helmet",
            "ai_verification": {
                "annotated_video": "annotated/review.mp4",
                "no_helmet_hits": 9,
                "snapshots": [{"image": "snapshots/frame.jpg", "frame_idx": 1, "t_sec": 1.0, "conf": 0.9}],
                "step1_has_violation": True,
                "plate_detected": "29-X1 123.45",
            },
        })

        response = self.client.get(
            f"/citizen-report/{report['_id']}?view=authority"
        )

        self.assertEqual(response.status_code, 200)
        info_position = response.data.find("Thông tin người gửi".encode())
        decision_position = response.data.find("Quyết định của cán bộ".encode())
        video_position = response.data.find("Video đã phân tích".encode())
        self.assertGreaterEqual(info_position, 0)
        self.assertGreater(decision_position, info_position)
        self.assertGreater(video_position, decision_position)
        self.assertIn("Lưu quyết định".encode(), response.data)
        self.assertNotIn("Số khung AI gắn cờ".encode(), response.data)
        self.assertIn(b'name="resolution"', response.data)
        self.assertIn(b'value="no_plate"', response.data)
        self.assertIn(b'value="unreadable"', response.data)
        self.assertIn(b'<details class="analysis-details report-snapshots-details">', response.data)
        self.assertIn("Hành vi người gửi phản ánh: Không đội mũ bảo hiểm".encode(), response.data)

    def test_manual_plate_review_supports_plate_missing_and_unreadable(self):
        cases = (
            ("present", "30-BB 123.45", "30-BB 123.45 · Đã đối chiếu thủ công"),
            ("no_plate", "", "Xe không có biển số"),
            ("unreadable", "", "Có biển số nhưng không đọc được"),
        )
        for resolution, plate, expected_text in cases:
            report = self.store.insert("citizen_reports", {
                "status": "done",
                "reporter_name": "Test",
                "ai_verification": {
                    "step1_has_violation": True,
                    "plate_detected": "29-X1... (AI OCR)",
                    "plate_status": "UNREADABLE",
                },
            })

            response = self.client.post(
                f"/citizen-report/{report['_id']}/plate",
                data={"resolution": resolution, "plate": plate},
            )

            saved = self.store.get("citizen_reports", report["_id"])
            self.assertEqual(response.status_code, 302)
            self.assertEqual(saved["plate_review"]["status"], resolution)
            self.assertEqual(saved["plate_review"]["plate"], plate or None)
            self.assertEqual(
                saved["ai_verification"]["plate_detected"],
                "29-X1... (AI OCR)",
            )
            detail = self.client.get(
                f"/citizen-report/{report['_id']}?view=authority"
            )
            self.assertIn(expected_text.encode(), detail.data)

        invalid_report = self.store.insert("citizen_reports", {
            "status": "done",
        })
        invalid_response = self.client.post(
            f"/citizen-report/{invalid_report['_id']}/plate",
            data={"resolution": "present", "plate": ""},
        )
        self.assertEqual(invalid_response.status_code, 400)
        self.assertIsNone(self.store.get("citizen_reports", invalid_report["_id"]).get("plate_review"))

    def test_manual_plate_review_is_locked_after_final_staff_decision(self):
        for decision in ("approved", "rejected"):
            report = self.store.insert("citizen_reports", {
                "status": "done",
                "review_status": decision,
                "ai_plate_match": "unverifiable" if decision == "approved" else None,
                "ai_verification": {"step1_has_violation": True},
                "plate_review": {"status": "no_plate"},
            })

            detail = self.client.get(
                f"/citizen-report/{report['_id']}?view=authority"
            )
            response = self.client.post(
                f"/citizen-report/{report['_id']}/plate",
                data={"resolution": "present", "plate": "30-BB 123.45"},
            )

            self.assertEqual(response.status_code, 409)
            self.assertNotIn(b'id="plateResolution"', detail.data)
            self.assertIn("đã khóa sau quyết định".encode(), detail.data)
            self.assertIn(b'<details class="analysis-details">', detail.data)
            self.assertEqual(
                self.store.get("citizen_reports", report["_id"])["plate_review"]["status"],
                "no_plate",
            )

    def test_citizen_plate_confirmation_gates_helmet_dashboard_and_saves_correction(self):
        access_token = "plate-confirmation-token"
        video = self.store.insert("videos", {"original_name": "evidence.mp4"})
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "reporter_name": "Test",
            "analysis_id": "analysis-plate-confirmation",
            "video_id": video["_id"],
            "access_token_hash": app_module._token_digest(access_token),
            "citizen_plate_confirmation_required": True,
            "ai_verification": {"plate_detected": "29-X1 123.45"},
        })
        analysis = self.store.insert("analyses", {
            "_id": report["analysis_id"],
            "video_id": video["_id"],
            "citizen_report_id": report["_id"],
            "analysis_type": "citizen_report",
            "citizen_plate_confirmation_required": True,
            "source_label": "Cổng tiếp nhận thông tin người dân",
            "model": "both",
            "status": "done",
            "progress": 100,
            "violations": 1,
            "created_at": 1,
        })
        citizen_client = app_module.app.test_client()
        with citizen_client.session_transaction() as session:
            session["csrf_token"] = "test-csrf-token"

        with patch.object(app_module.detector, "available_models", return_value=[]):
            pending_dashboard = self.client.get("/api/dashboard")
        self.assertNotIn(analysis["_id"], pending_dashboard.json["history_html"])
        direct_analysis = self.client.get(f"/analysis/{analysis['_id']}")
        self.assertEqual(direct_analysis.status_code, 302)
        self.assertEqual(direct_analysis.headers["Location"], "/citizen-reports")

        detail = citizen_client.get(
            f"/citizen-report/{report['_id']}?access_token={access_token}"
        )
        self.assertIn(b"29-X1 123.45", detail.data)
        analysis_start = detail.data.find("<h2>Kết quả phân tích</h2>".encode())
        details_start = detail.data.find(b'<details class="analysis-details">', analysis_start)
        self.assertGreaterEqual(analysis_start, 0)
        self.assertGreater(details_start, analysis_start)
        self.assertNotIn("Độ tin cậy AI".encode(), detail.data[analysis_start:details_start])
        self.assertNotIn("Biển số AI đọc".encode(), detail.data[analysis_start:details_start])
        self.assertIn(b'name="status" value="correct"', detail.data)
        self.assertIn(b'name="status" value="incorrect"', detail.data)
        confirmation_position = detail.data.find("Xác nhận biển số để chuyển hồ sơ".encode())
        video_position = detail.data.find("Video gốc — toàn bộ clip".encode())
        self.assertGreaterEqual(confirmation_position, 0)
        self.assertGreater(video_position, confirmation_position)
        self.assertIn("Chờ bạn xác nhận biển số".encode(), detail.data)
        self.assertNotIn("Chờ cán bộ xem xét".encode(), detail.data)
        authority_detail = self.client.get(
            f"/citizen-report/{report['_id']}?view=authority"
        )
        self.assertIn("đang chờ người gửi xác nhận biển số".encode(), authority_detail.data)

        invalid_access = citizen_client.post(
            f"/citizen-report/{report['_id']}/plate-confirmation",
            data={
                "_csrf_token": "test-csrf-token",
                "access_token": "wrong-token",
                "status": "correct",
            },
        )
        self.assertEqual(invalid_access.status_code, 404)

        with patch.object(app_module.notify, "on_citizen_plate_confirmed") as notify_staff:
            response = citizen_client.post(
                f"/citizen-report/{report['_id']}/plate-confirmation",
                data={
                    "_csrf_token": "test-csrf-token",
                    "access_token": access_token,
                    "status": "incorrect",
                    "corrected_plate": " 30-BB 123.45 ",
                },
            )

        self.assertEqual(response.status_code, 302)
        notify_staff.assert_called_once_with(report["_id"])
        saved_report = self.store.get("citizen_reports", report["_id"])
        saved_analysis = self.store.get("analyses", analysis["_id"])
        self.assertEqual(
            saved_report["citizen_plate_confirmation"]["corrected_plate"],
            "30-BB 123.45",
        )
        self.assertEqual(
            saved_analysis["citizen_plate_confirmation"]["confirmed_plate"],
            "30-BB 123.45",
        )
        self.assertEqual(
            saved_report["ai_verification"]["plate_detected"],
            "29-X1 123.45",
        )
        verified_detail = citizen_client.get(
            f"/citizen-report/{report['_id']}?access_token={access_token}"
        )
        self.assertIn("Bạn đã báo AI đọc sai".encode(), verified_detail.data)
        self.assertIn(b"30-BB 123.45", verified_detail.data)

        dashboard = self.client.get("/api/dashboard")
        self.assertIn(analysis["_id"], dashboard.json["history_html"])
        self.assertIn("30-BB 123.45", dashboard.json["history_html"])
        direct_analysis = self.client.get(f"/analysis/{analysis['_id']}")
        self.assertIn(
            f"/citizen-report/{report['_id']}?view=authority",
            direct_analysis.headers["Location"],
        )

    def test_citizen_plate_confirmation_accepts_ai_reading(self):
        access_token = "correct-plate-token"
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "access_token_hash": app_module._token_digest(access_token),
            "citizen_plate_confirmation_required": True,
            "ai_verification": {"plate_detected": "59-X1 123.45"},
        })
        citizen_client = app_module.app.test_client()
        with citizen_client.session_transaction() as session:
            session["csrf_token"] = "test-csrf-token"

        with patch.object(app_module.notify, "on_citizen_plate_confirmed"):
            response = citizen_client.post(
                f"/citizen-report/{report['_id']}/plate-confirmation",
                data={
                    "_csrf_token": "test-csrf-token",
                    "access_token": access_token,
                    "status": "correct",
                },
            )

        self.assertEqual(response.status_code, 302)
        confirmation = self.store.get(
            "citizen_reports", report["_id"]
        )["citizen_plate_confirmation"]
        self.assertEqual(confirmation["status"], "correct")
        self.assertEqual(confirmation["confirmed_plate"], "59-X1 123.45")
        self.assertIsNone(confirmation["corrected_plate"])

    def test_normal_video_review_is_audited(self):
        analysis = self.store.insert("analyses", {"status": "done"})

        response = self.client.post(
            f"/analysis/{analysis['_id']}/review",
            data={"decision": "inconclusive", "reason": "Video bị che khuất."},
        )
        reviewed = self.store.get("analyses", analysis["_id"])

        self.assertEqual(response.status_code, 302)
        self.assertEqual(reviewed["review_status"], "inconclusive")
        self.assertEqual(reviewed["reviewer"], "reviewer")
        self.assertEqual(reviewed["review_reason"], "Video bị che khuất.")
        self.assertEqual(len(reviewed["review_history"]), 1)

    def test_incomplete_ocr_plate_is_never_a_match(self):
        status, _ = ocr.compare_plates("", "59-X1... (1 phần)")

        self.assertEqual(status, "UNREADABLE")

    def test_video_upload_checks_decodability_and_removes_invalid_file(self):
        class UnreadableCapture:
            def __init__(self):
                self.released = False

            def isOpened(self):
                return False

            def release(self):
                self.released = True

        fake_file = Mock()
        fake_file.save.side_effect = lambda path: Path(path).write_bytes(b"not video")
        filename = "unreadable.mp4"
        capture = UnreadableCapture()
        original_unlink = Path.unlink

        def unlink_after_release(path, *args, **kwargs):
            self.assertTrue(capture.released)
            return original_unlink(path, *args, **kwargs)

        with patch.object(app_module.cv2, "VideoCapture", return_value=capture), \
                patch.object(Path, "unlink", new=unlink_after_release):
            with self.assertRaisesRegex(ValueError, "không đọc được"):
                self.real_save_uploaded_video(fake_file, filename)

        self.assertFalse((config.VIDEO_DIR / filename).exists())
        self.assertTrue(capture.released)

    def test_video_upload_accepts_duration_over_previous_limit(self):
        class LongCapture:
            def __init__(self):
                self.released = False

            def isOpened(self):
                return True

            def get(self, property_id):
                return {
                    cv2.CAP_PROP_FRAME_COUNT: 3000,
                    cv2.CAP_PROP_FPS: 10,
                }.get(property_id, 0)

            def read(self):
                return True, np.zeros((32, 32, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        fake_file = Mock()
        fake_file.save.side_effect = lambda path: Path(path).write_bytes(b"video")
        capture = LongCapture()
        saved_path = config.VIDEO_DIR / "long.mp4"
        with patch.object(app_module.cv2, "VideoCapture", return_value=capture):
            self.assertEqual(
                self.real_save_uploaded_video(fake_file, "long.mp4"),
                saved_path,
            )

        self.assertTrue(capture.released)
        self.assertTrue(saved_path.exists())
        saved_path.unlink()

        route_capture = LongCapture()
        with patch.object(app_module, "_save_uploaded_video", self.real_save_uploaded_video), \
                patch.object(app_module.cv2, "VideoCapture", return_value=route_capture):
            response = self.client.post(
                "/citizen-report",
                data={
                    "reporter_name": "Nguyen Van A",
                    "reporter_phone": "0912345678",
                    "reported_violation_type": "helmet",
                    "privacy_consent": "yes",
                    "video": (io.BytesIO(b"video"), "long.mp4"),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 302)
        self.assertTrue(route_capture.released)
        reports = self.store.find("citizen_reports")
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["reported_violation_type"], "helmet")
        self.pool.submit.assert_called_once()
        (config.VIDEO_DIR / reports[0]["video_filename"]).unlink()

    def test_citizen_access_token_only_opens_its_report_and_media(self):
        from app import _token_digest

        video_path = config.VIDEO_DIR / "private-report.mp4"
        video_path.write_bytes(b"private")
        token = "private-access-token"
        report = self.store.insert("citizen_reports", {
            "video_filename": video_path.name,
            "status": "needs_review",
            "access_token_hash": _token_digest(token),
            "ai_verification": {},
        })

        anonymous_client = app_module.app.test_client()
        detail_without_token = anonymous_client.get(f"/citizen-report/{report['_id']}")
        detail_with_token = anonymous_client.get(
            f"/citizen-report/{report['_id']}?access_token={token}"
        )
        media_with_token = anonymous_client.get(
            f"/media/videos/{video_path.name}?access_token={token}"
        )
        unrelated_media = anonymous_client.get(
            f"/media/videos/other.mp4?access_token={token}"
        )

        self.assertEqual(detail_without_token.status_code, 404)
        self.assertEqual(detail_with_token.status_code, 200)
        self.assertEqual(media_with_token.status_code, 200)
        self.assertEqual(unrelated_media.status_code, 404)
        media_with_token.close()

    def test_review_decision_records_reviewer_time_and_reason(self):
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "ai_status": "needs_review",
            "review_status": "pending",
            "ai_verification": {"plate_detected": "59-X1 123.45"},
        })

        detail = self.client.get(
            f"/citizen-report/{report['_id']}?view=authority"
        )
        self.assertIn(b'name="ai_plate_match" required', detail.data)
        self.assertIn("AI đọc đúng — khớp với video".encode(), detail.data)

        missing_plate_check = self.client.post(
            f"/citizen-report/{report['_id']}/review",
            data={"decision": "approved", "reason": "Đã đối chiếu video gốc."},
        )
        self.assertEqual(missing_plate_check.status_code, 400)
        self.assertEqual(
            self.store.get("citizen_reports", report["_id"])["review_status"],
            "pending",
        )

        response = self.client.post(
            f"/citizen-report/{report['_id']}/review",
            data={
                "decision": "approved",
                "reason": "Đã đối chiếu video gốc.",
                "ai_plate_match": "correct",
            },
        )
        reviewed = self.store.get("citizen_reports", report["_id"])

        self.assertEqual(response.status_code, 302)
        self.assertEqual(reviewed["status"], "done")
        self.assertEqual(reviewed["review_status"], "approved")
        self.assertEqual(reviewed["ai_plate_match"], "correct")
        self.assertEqual(reviewed["reviewer"], "reviewer")
        self.assertTrue(reviewed["reviewed_at"])
        self.assertEqual(reviewed["review_reason"], "Đã đối chiếu video gốc.")
        self.assertEqual(len(reviewed["review_history"]), 1)
        self.assertEqual(reviewed["review_history"][0]["ai_plate_match"], "correct")

    def test_review_can_approve_without_ai_plate_only_as_unverifiable(self):
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "review_status": "pending",
            "ai_verification": {"plate_detected": ""},
        })

        detail = self.client.get(
            f"/citizen-report/{report['_id']}?view=authority"
        )
        self.assertIn(
            "AI không đọc được biển số; đã kiểm tra video".encode(),
            detail.data,
        )

        invalid_match = self.client.post(
            f"/citizen-report/{report['_id']}/review",
            data={
                "decision": "approved",
                "reason": "Đã kiểm tra video.",
                "ai_plate_match": "correct",
            },
        )
        confirmed_unreadable = self.client.post(
            f"/citizen-report/{report['_id']}/review",
            data={
                "decision": "approved",
                "reason": "Đã kiểm tra video.",
                "ai_plate_match": "unverifiable",
            },
        )

        self.assertEqual(invalid_match.status_code, 400)
        self.assertEqual(confirmed_unreadable.status_code, 302)
        self.assertEqual(
            self.store.get("citizen_reports", report["_id"])["ai_plate_match"],
            "unverifiable",
        )

    def test_approved_report_without_plate_check_can_be_reconfirmed(self):
        report = self.store.insert("citizen_reports", {
            "status": "done",
            "review_status": "approved",
            "reviewer": "reviewer",
            "reviewed_at": 1,
            "review_reason": "Đã xem video.",
            "ai_verification": {
                "step1_has_violation": True,
                "plate_detected": "59-X1 123.45",
            },
        })

        detail = self.client.get(
            f"/citizen-report/{report['_id']}?view=authority"
        )
        reports_page = self.client.get("/citizen-reports")

        self.assertEqual(detail.status_code, 200)
        self.assertIn(
            "Quyết định duyệt trước đây chưa lưu xác nhận đối chiếu biển số AI".encode(),
            detail.data,
        )
        self.assertIn("Cần bổ sung đối chiếu biển số".encode(), detail.data)
        self.assertIn("Cần bổ sung đối chiếu biển số".encode(), reports_page.data)
        self.assertIn(b'id="aiPlateMatch"', detail.data)
        self.assertIn(b'id="plateResolution"', detail.data)
        self.assertIn("Đã xem video.".encode(), detail.data)
        plate_update = self.client.post(
            f"/citizen-report/{report['_id']}/plate",
            data={"resolution": "present", "plate": "59-X1 123.45"},
        )
        self.assertEqual(plate_update.status_code, 302)
        self.assertEqual(
            self.store.get("citizen_reports", report["_id"])["plate_review"]["plate"],
            "59-X1 123.45",
        )

    def test_review_requires_reason_and_valid_status(self):
        report = self.store.insert("citizen_reports", {"status": "done"})

        no_reason = self.client.post(
            f"/citizen-report/{report['_id']}/review",
            data={"decision": "approved"},
        )
        invalid_decision = self.client.post(
            f"/citizen-report/{report['_id']}/review",
            data={"decision": "needs_review", "reason": "reason"},
        )

        self.assertEqual(no_reason.status_code, 400)
        self.assertEqual(invalid_decision.status_code, 400)

    def test_near_match_plate_requires_manual_comparison(self):
        status, _ = ocr.compare_plates("59X112345", "59-X1 123.46")

        self.assertEqual(status, "SIMILAR")
        self.assertEqual(
            ocr.compare_plates("59X112345", "59-X1 123.45")[0],
            "MATCHED",
        )

    def _run_citizen_analysis(self, detections):
        class FakeCapture:
            def __init__(self):
                self.frames_read = 0

            def isOpened(self):
                return True

            def get(self, property_id):
                values = {
                    cv2.CAP_PROP_FPS: 10,
                    cv2.CAP_PROP_FRAME_COUNT: 2,
                    cv2.CAP_PROP_FRAME_WIDTH: 32,
                    cv2.CAP_PROP_FRAME_HEIGHT: 32,
                }
                return values[property_id]

            def read(self):
                if self.frames_read >= 2:
                    return False, None
                self.frames_read += 1
                return True, np.zeros((32, 32, 3), dtype=np.uint8)

            def release(self):
                pass

        report = self.store.insert("citizen_reports", {
            "video_filename": "citizen-analysis.mp4",
            "analysis_id": "analysis-citizen",
            "model": "both",
            "conf": 0.3,
            "stride": 1,
            "reported_vehicle": "xe máy",
        })
        self.store.insert("analyses", {"_id": "analysis-citizen"})
        with patch.object(citizen_pipeline, "store", self.store), \
                patch.object(citizen_pipeline.cv2, "VideoCapture", return_value=FakeCapture()), \
                patch.object(citizen_pipeline.cv2, "VideoWriter", return_value=Mock()), \
                patch.object(citizen_pipeline.cv2, "VideoWriter_fourcc", return_value=0), \
                patch.object(citizen_pipeline.cv2, "imwrite", return_value=True), \
                patch.object(citizen_pipeline.detector, "detect", return_value=detections), \
                patch.object(
                    rider_detector, "detect_traffic_objects",
                    return_value=([], [], []),
                ), \
                patch.object(rider_detector, "is_violation", return_value=(True, "test")), \
                patch.object(pipeline.reid, "extract_feature", return_value=None), \
                patch.object(citizen_pipeline, "_reencode_h264", return_value=False), \
                patch.object(notify, "on_citizen_report_done"):
            citizen_pipeline.verify_citizen_report(report["_id"])
        return self.store.get("citizen_reports", report["_id"])

    def test_no_model_detections_are_inconclusive_not_a_negative_decision(self):
        report = self._run_citizen_analysis([])

        self.assertEqual(report["status"], "done")
        self.assertEqual(report["ai_status"], "inconclusive")
        self.assertEqual(report["review_status"], "pending")
        self.assertFalse(report["ai_verification"]["step1_has_violation"])
        self.assertEqual(report["ai_verification"]["detected_person_count"], 0)
        self.assertIn("không xác nhận", report["ai_verification"]["confirmation_message"])

    def test_model_candidate_requires_officer_review(self):
        report = self._run_citizen_analysis([{
            "cls": config.CLS_NO_HELMET,
            "name": "no_helmet",
            "conf": 0.92,
            "box": [10, 5, 20, 15],
        }])

        self.assertEqual(report["status"], "done")
        self.assertEqual(report["ai_status"], "needs_review")
        self.assertEqual(report["review_status"], "pending")
        self.assertEqual(report["ai_verification"]["result_status"], "needs_review")
        self.assertEqual(report["ai_verification"]["detected_person_count"], 1)
        self.assertIn("chưa phải kết luận", report["ai_verification"]["confirmation_message"])

    def test_citizen_analysis_counts_distinct_riders_not_detection_frames(self):
        report = self._run_citizen_analysis([
            {
                "cls": config.CLS_NO_HELMET,
                "name": "no_helmet",
                "conf": 0.92,
                "box": [2, 5, 8, 11],
            },
            {
                "cls": config.CLS_NO_HELMET,
                "name": "no_helmet",
                "conf": 0.91,
                "box": [20, 5, 26, 11],
            },
        ])

        self.assertEqual(report["ai_verification"]["detected_person_count"], 2)
        self.assertEqual(report["ai_verification"]["no_helmet_frame_hits"], 2)
        self.assertIn("2 người", report["ai_verification"]["confirmation_message"])
        analysis = self.store.get("analyses", report["analysis_id"])
        self.assertEqual(analysis["violations"], 2)
        detail_page = self.client.get(
            f"/citizen-report/{report['_id']}?view=authority"
        )
        self.assertIn("Số người AI ghi nhận".encode(), detail_page.data)
        self.assertIn("2 người".encode(), detail_page.data)

    def test_traffic_page_hides_threshold_controls_and_requires_frame_capture(self):
        source = {
            "title": "Camera mẫu",
            "url": "https://example.test/video",
            "author": "Kênh",
            "author_url": "https://example.test",
            "note": "Camera cố định.",
        }
        video = {"filename": "camera.mp4", "original_name": "camera.mp4"}
        with patch.object(app_module, "_traffic_source", return_value=source), \
                patch.object(app_module, "_register_traffic_source", return_value=video):
            response = self.client.get("/traffic-source/camera")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Thay video", response.data)
        self.assertIn("Chụp khung hình hiện tại".encode(), response.data)
        self.assertIn(b'display:none', response.data)
        self.assertIn(b'id="calibrationEditor" style="display:none"', response.data)
        html = response.get_data(as_text=True)
        replacement_start = html.index('id="replacementVideo"')
        replacement_form_end = html.index("</form>", replacement_start)
        analyze_button = html.index('id="analyzeButton"')
        analyze_button_start = html.rindex("<button", 0, analyze_button)
        calibration_editor = html.index('id="calibrationEditor"')
        self.assertLess(replacement_form_end, analyze_button)
        self.assertLess(analyze_button, calibration_editor)
        self.assertIn('form="trafficForm"', html[analyze_button_start:analyze_button])
        self.assertNotIn(b'name="conf"', response.data)
        self.assertNotIn(b'name="motorcycle_conf"', response.data)
        self.assertNotIn(b'name="stride"', response.data)

    def test_traffic_history_reopens_saved_results_without_queueing_analysis(self):
        source_path = config.VIDEO_DIR / "traffic-camera.mp4"
        source_path.write_bytes(b"video")
        source = {
            "title": "Camera mẫu",
            "url": "https://example.test/video",
            "note": "Camera cố định.",
            "filename": source_path.name,
        }
        video = self.store.insert("videos", {
            "original_name": "traffic-camera.mp4",
            "filename": source_path.name,
        })
        analysis = self.store.insert("analyses", {
            "video_id": video["_id"],
            "analysis_type": "red_light",
            "source_label": source["title"],
            "status": "done",
            "progress": 100,
            "traffic_violations": 1,
            "lane_violations": 1,
            "traffic_events": [{
                "index": 1,
                "image": "evidence/red-light.jpg",
                "violation_label": "Vượt đèn đỏ",
                "time_sec": 1.5,
                "lane_name": "Làn đi thẳng",
                "movement_name": "Đi thẳng",
                "track_id": 1,
                "confidence": 0.9,
                "red_ratio": 0.8,
            }],
            "lane_events": [{
                "index": 1,
                "image": "evidence/wrong-lane.jpg",
                "time_sec": 2.5,
                "violation_label": "Sai làn",
                "vehicle_type": "Ô tô",
                "lane_name": "Làn đi thẳng",
                "track_id": 2,
                "confidence": 0.9,
            }],
            "created_at": 1795946400,
        })

        original_loads = json.loads
        with patch.object(
            app_module.json,
            "loads",
            side_effect=lambda value: (
                {"camera": source} if value == config.TRAFFIC_SOURCES_PATH.read_text(
                    encoding="utf-8"
                ) else original_loads(value)
            ),
        ):
            page = self.client.get("/traffic")

        self.assertEqual(page.status_code, 200)
        self.assertIn("Mở video nguồn".encode(), page.data)
        self.assertIn(b'class="btn" href="/traffic-source/camera"', page.data)
        self.assertIn("Lịch sử phân tích đèn đỏ".encode(), page.data)
        self.assertIn(f"/analysis/{analysis['_id']}".encode(), page.data)

        result = self.client.get(f"/analysis/{analysis['_id']}")

        self.assertEqual(result.status_code, 200)
        self.assertIn("Vượt đèn đỏ".encode(), result.data)
        self.assertIn("Sai làn".encode(), result.data)
        self.assertIn(b"traffic-analysis-page", result.data)
        self.assertIn(b"traffic-events/review", result.data)
        self.assertIn("Đánh dấu không vi phạm".encode(), result.data)
        self.assertIn(b'type="checkbox"', result.data)
        self.assertNotIn(b'type="radio"', result.data)
        self.assertIn("Nhấn để phóng to".encode(), result.data)
        self.assertNotIn("Mã theo dõi AI".encode(), result.data)
        self.assertNotIn("Độ tin cậy nhận diện".encode(), result.data)
        self.assertNotIn("điểm ảnh đỏ trong vùng đèn".encode(), result.data)
        self.assertNotIn("Lưu quyết định".encode(), result.data)
        self.pool.submit.assert_not_called()

    def test_traffic_events_default_to_violation_unless_marked_no_violation(self):
        video = self.store.insert("videos", {
            "original_name": "traffic.mp4",
            "filename": "traffic.mp4",
        })
        analysis = self.store.insert("analyses", {
            "video_id": video["_id"],
            "analysis_type": "red_light",
            "status": "done",
            "traffic_violations": 1,
            "lane_violations": 1,
            "traffic_events": [{
                "index": 1,
                "image": "evidence/red-light.jpg",
                "violation_label": "Vượt đèn đỏ",
                "time_sec": 12.0,
                "crossing_time_sec": 11.5,
                "lane_name": "Làn đi thẳng",
                "movement_name": "Đi thẳng",
                "track_id": 3,
                "confidence": 0.9,
                "red_ratio": 0.8,
            }],
            "lane_events": [{
                "index": 1,
                "image": "evidence/wrong-lane.jpg",
                "time_sec": 14.0,
                "violation_label": "Sai làn",
                "vehicle_type": "Ô tô",
                "lane_name": "Làn đi thẳng",
                "track_id": 4,
                "confidence": 0.85,
            }],
        })

        page = self.client.get(f"/analysis/{analysis['_id']}")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Xe cắt vạch lúc 00:11.5".encode(), page.data)
        self.assertIn("AI ghi nhận lúc 00:12".encode(), page.data)
        self.assertNotIn(b'name="decision"', page.data)

        final_decision = self.client.post(
            f"/analysis/{analysis['_id']}/review",
            data={"decision": "approved", "reason": "Đã kiểm tra video"},
        )
        self.assertEqual(final_decision.status_code, 409)

        defaults_saved = self.client.post(
            f"/analysis/{analysis['_id']}/traffic-events/review",
            data={},
        )
        self.assertEqual(defaults_saved.status_code, 302)
        defaults = self.store.get("analyses", analysis["_id"])
        self.assertEqual(defaults["traffic_confirmed_violations"], 2)
        self.assertEqual(defaults["traffic_dismissed_events"], 0)
        self.assertEqual(defaults["traffic_pending_reviews"], 0)

        saved = self.client.post(
            f"/analysis/{analysis['_id']}/traffic-events/review",
            data={"red_light_1": "dismissed"},
        )
        self.assertEqual(saved.status_code, 302)
        reviewed = self.store.get("analyses", analysis["_id"])
        self.assertEqual(reviewed["traffic_confirmed_violations"], 1)
        self.assertEqual(reviewed["traffic_dismissed_events"], 1)
        self.assertEqual(reviewed["traffic_pending_reviews"], 0)
        self.assertEqual(
            reviewed["traffic_events"][0]["review_history"][-1]["decision"],
            "dismissed",
        )
        self.assertEqual(
            reviewed["lane_events"][0]["review_history"][-1]["decision"],
            "confirmed",
        )

        approved = self.client.post(
            f"/analysis/{analysis['_id']}/review",
            data={"decision": "approved", "reason": "Đã kiểm tra từng sự kiện"},
        )
        self.assertEqual(approved.status_code, 302)

    def test_replacing_traffic_video_keeps_old_video_and_calibration(self):
        old_path = config.VIDEO_DIR / "camera-old.mp4"
        old_path.write_bytes(b"old")
        source = {"title": "Camera mẫu", "url": "https://example.test/video"}
        old_video = self.store.insert("videos", {
            "source_id": "camera",
            "filename": old_path.name,
            "traffic_config": CALIBRATION,
            "keep_source": True,
        })
        source_row = self.store.insert("traffic_sources", {
            "source_id": "camera", "active_video_id": old_video["_id"],
        })

        with patch.object(app_module, "_traffic_source", return_value=source):
            response = self.client.post(
                "/traffic-source/camera/replace-video",
                data={"video": (io.BytesIO(b"new"), "replacement.mp4")},
                content_type="multipart/form-data",
            )

        updated_source = self.store.get("traffic_sources", source_row["_id"])
        active = self.store.get("videos", updated_source["active_video_id"])
        self.assertEqual(response.status_code, 302)
        self.assertNotEqual(active["_id"], old_video["_id"])
        self.assertEqual(active["traffic_config"], CALIBRATION)
        self.assertTrue(old_path.is_file())
        self.assertTrue((config.VIDEO_DIR / active["filename"]).is_file())

    def test_traffic_analysis_uses_fixed_sampling_and_confidence_defaults(self):
        source = {"title": "Camera mẫu", "url": "https://example.test/video"}
        video = self.store.insert("videos", {"filename": "camera.mp4"})

        with patch.object(app_module, "_traffic_source", return_value=source), \
                patch.object(app_module, "_register_traffic_source", return_value=video):
            response = self.client.post(
                "/traffic-source/camera/analyze",
                data={
                    "traffic_config": json.dumps(CALIBRATION),
                    "conf": "0.95",
                    "motorcycle_conf": "0.95",
                    "stride": "30",
                },
            )

        analysis = self.store.find("analyses")[0]
        self.assertEqual(response.status_code, 302)
        self.assertEqual(analysis["conf"], config.TRAFFIC_DEFAULT_CONFIDENCE)
        self.assertEqual(
            analysis["motorcycle_conf"],
            config.TRAFFIC_DEFAULT_MOTORCYCLE_CONFIDENCE,
        )
        self.assertEqual(analysis["stride"], config.TRAFFIC_DEFAULT_STRIDE)
        self.assertEqual(analysis["source_label"], source["title"])
        self.assertEqual(analysis["traffic_config"], traffic_signal.validate_traffic_config(CALIBRATION))


if __name__ == "__main__":
    unittest.main()
