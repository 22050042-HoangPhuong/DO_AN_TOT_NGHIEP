"""Hệ thống phát hiện người điều khiển xe máy không đội mũ bảo hiểm + nhận diện biển số.
Chạy:  python app.py   ->  http://localhost:5000"""
import json
import hashlib
import hmac
import re
import secrets
import sys
from pathlib import Path
from urllib.parse import urlsplit
from functools import wraps

import cv2
_app_dir = Path(__file__).resolve().parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template, request,
                   send_from_directory, session, url_for)

import config
from core import citizen_pipeline, detector, notify, pipeline, report, traffic_signal
from core.store import store, now

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=config.env("SESSION_COOKIE_SECURE", "0") == "1",
)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
pool = ThreadPoolExecutor(max_workers=2)  # xử lý đa luồng để không bị nghẽn hàng đợi

ALLOWED = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def local_authority_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        session["role"] = "authority"
        session.setdefault("username", "local")
        return view(*args, **kwargs)
    return wrapped


def _token_digest(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _has_report_access(report_row, token):
    token_hash = report_row.get("access_token_hash", "")
    return bool(token and token_hash and hmac.compare_digest(
        token_hash, _token_digest(token)
    ))


def _public_report_media_allowed(report_row, rel):
    if rel == f"videos/{report_row.get('video_filename', '')}":
        return True
    result = report_row.get("ai_verification") or {}
    if rel == result.get("annotated_video"):
        return True
    prefix = f"evidence/reports/{report_row['_id']}/"
    return rel.startswith(prefix)


def _save_uploaded_video(file_storage, filename):
    path = config.VIDEO_DIR / filename
    capture = None
    try:
        file_storage.save(path)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError("Tệp tải lên không đọc được như video.")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count < 1 or fps <= 0:
            raise ValueError("Video không có thông tin khung hình hợp lệ.")
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise ValueError("Không đọc được khung hình đầu tiên của video.")
    except Exception:
        if capture is not None:
            capture.release()
            capture = None
        path.unlink(missing_ok=True)
        raise
    finally:
        if capture is not None:
            capture.release()
    return path


@app.template_filter("dt")
def _dt(ts):
    return time.strftime("%d/%m/%Y %H:%M", time.localtime(ts)) if ts else "-"


@app.template_filter("mmss")
def _mmss(sec):
    sec = sec or 0
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


@app.context_processor
def _inject():
    unread = len(store.find("notifications", {"read": False}))
    csrf_token = session.setdefault("csrf_token", secrets.token_urlsafe(32))
    return {
        "unread": unread,
        "mail_ok": notify.email_configured(),
        "csrf_token": csrf_token,
    }


@app.before_request
def validate_csrf_token():
    if request.method != "POST":
        return None
    expected = session.get("csrf_token", "")
    supplied = request.form.get("_csrf_token", "")
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        abort(400, description="Invalid or missing CSRF token.")
    return None


@app.after_request
def set_security_headers(response):
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


@app.route("/login", methods=["GET", "POST"])
def login():
    return redirect(url_for("index"))


def _traffic_source(source_id):
    sources = json.loads(config.TRAFFIC_SOURCES_PATH.read_text(encoding="utf-8"))
    source = sources.get(source_id)
    if not source:
        abort(404)
    filename = source.get("filename", "")
    if not filename or Path(filename).name != filename:
        raise ValueError(f"Invalid local filename for traffic source {source_id}.")
    return source


def _register_traffic_source(source_id, source):
    source_rows = store.find("traffic_sources", {"source_id": source_id}, limit=1)
    if source_rows:
        active = store.get("videos", source_rows[0].get("active_video_id", ""))
        if active and (config.VIDEO_DIR / active.get("filename", "")).is_file():
            return active

    existing = store.find(
        "videos", {"source_id": source_id}, sort=("created_at", -1), limit=1
    )
    video = existing[0] if existing else None
    if not video or not (config.VIDEO_DIR / video.get("filename", "")).is_file():
        video_path = config.VIDEO_DIR / source["filename"]
        if not video_path.is_file():
            abort(404, description=f"Local source video is missing: {video_path}")
        video = store.insert("videos", {
            "source_id": source_id,
            "original_name": source["title"],
            "filename": source["filename"],
            "source": "youtube",
            "source_url": source["url"],
            "keep_source": True,
            "created_at": now(),
        })
    store.update("videos", video["_id"], {
        "source_url": source["url"],
        "keep_source": True,
    })
    video.update({"source_url": source["url"], "keep_source": True})

    if source_rows:
        store.update("traffic_sources", source_rows[0]["_id"], {
            "active_video_id": video["_id"],
        })
    else:
        store.insert("traffic_sources", {
            "source_id": source_id,
            "active_video_id": video["_id"],
        })
    return video


# ---------------- Cổng tiếp nhận tin báo người dân ----------------
@app.route("/citizen-report", methods=["GET", "POST"])
def citizen_report():
    if request.method == "GET":
        return render_template(
            "citizen_report.html",
            intake_enabled=True,
            max_upload_mb=config.MAX_UPLOAD_MB,
        )

    f = request.files.get("video")
    if not f or not f.filename:
        flash("Vui lòng chọn tệp video bằng chứng.", "err")
        return redirect(url_for("citizen_report"))
    if request.form.get("privacy_consent") != "yes":
        flash("Cần xác nhận đã đọc thông tin sử dụng dữ liệu trước khi gửi.", "err")
        return redirect(url_for("citizen_report"))

    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        flash(f"Định dạng tệp {ext} không hỗ trợ ({', '.join(sorted(ALLOWED))}).", "err")
        return redirect(url_for("citizen_report"))

    reporter_name = request.form.get("reporter_name", "").strip()
    reporter_phone = request.form.get("reporter_phone", "").strip()
    reporter_email = request.form.get("reporter_email", "").strip()
    reported_plate = request.form.get("reported_plate", "").strip().upper()
    reported_violation_type = request.form.get("reported_violation_type", "").strip()
    if reported_violation_type != "helmet":
        flash("Hiện chỉ tiếp nhận tin báo không đội mũ bảo hiểm.", "err")
        return redirect(url_for("citizen_report"))
    if (not reporter_name or len(reporter_name) > 100
            or not reporter_phone.isdigit() or not 10 <= len(reporter_phone) <= 11
            or (reporter_email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", reporter_email))
            or len(reporter_email) > 254 or len(reported_plate) > 20):
        flash("Vui lòng kiểm tra họ tên, số điện thoại và email liên hệ.", "err")
        return redirect(url_for("citizen_report"))

    name = f"rep_{uuid.uuid4().hex[:12]}{ext}"
    try:
        _save_uploaded_video(f, name)
    except ValueError as exc:
        flash(str(exc), "err")
        return redirect(url_for("citizen_report"))

    mode = config.DETECT_MODE
    conf = config.HELMET_DEFAULT_CONF
    stride = config.HELMET_DEFAULT_STRIDE

    suspect_name = request.form.get("suspect_name", "").strip() or "Người điều khiển phương tiện"
    reported_vehicle = request.form.get("reported_vehicle", "").strip() or "Xe máy"

    access_token = secrets.token_urlsafe(32)
    rep = store.insert("citizen_reports", {
        "reporter_name": reporter_name,
        "reporter_phone": reporter_phone,
        "reporter_email": reporter_email,
        "suspect_name": suspect_name,
        "reported_vehicle": reported_vehicle,
        "reported_plate": reported_plate,
        "reported_violation_type": reported_violation_type,
        "citizen_plate_confirmation_required": True,
        "privacy_consent": True,
        "privacy_consent_at": now(),
        "privacy_notice_version": "prototype-1",
        "original_video_name": f.filename,
        "video_filename": name,
        "model": mode,
        "conf": conf,
        "stride": stride,
        "status": "queued",
        "ai_status": "pending",
        "review_status": "pending",
        "access_token_hash": _token_digest(access_token),
        "progress": 0,
        "created_at": now()
    })
    video = store.insert("videos", {
        "original_name": f.filename,
        "filename": name,
        "source": "citizen_portal",
        "source_label": "Cổng tiếp nhận thông tin người dân",
        "created_at": rep["created_at"],
    })
    analysis = store.insert("analyses", {
        "video_id": video["_id"],
        "citizen_report_id": rep["_id"],
        "analysis_type": "citizen_report",
        "citizen_plate_confirmation_required": True,
        "source_label": "Cổng tiếp nhận thông tin người dân",
        "model": mode,
        "conf": conf,
        "stride": stride,
        "status": "queued",
        "review_status": "pending",
        "progress": 0,
        "violations": 0,
        "created_at": rep["created_at"],
    })
    store.update("citizen_reports", rep["_id"], {
        "video_id": video["_id"],
        "analysis_id": analysis["_id"],
    })

    pool.submit(citizen_pipeline.verify_citizen_report, rep["_id"])
    flash(f"Đã tiếp nhận thông tin phản ánh #{rep['_id']}. Hệ thống AI đang tiến hành thẩm định...", "ok")
    return redirect(url_for(
        "citizen_report_detail", rid=rep["_id"], access_token=access_token
    ))


@app.route("/citizen-report/<rid>")
def citizen_report_detail(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    if session.get("role") != "authority" and not _has_report_access(
        rep, request.args.get("access_token", "")
    ):
        abort(404)
    ai = rep.get("ai_verification") or {}
    view = "authority" if session.get("role") == "authority" and request.args.get("view") == "authority" else "citizen"
    return render_template(
        "report_detail.html", r=rep, ai=ai, view=view,
        access_token=request.args.get("access_token", ""),
    )


@app.post("/citizen-report/<rid>/feedback")
def citizen_report_feedback(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    if session.get("role") != "authority" and not _has_report_access(
        rep, request.form.get("access_token", "")
    ):
        abort(404)
    status = request.form.get("status", "agree")
    notes = request.form.get("notes", "").strip()
    if status not in ("agree", "disagree") or len(notes) > 2000:
        abort(400)
    feedback = {
        "status": status,
        "notes": notes,
        "submitted_at": now()
    }
    store.update("citizen_reports", rid, {"citizen_feedback": feedback})
    flash("Đã ghi nhận ý kiến xác nhận của người báo tin về kết quả AI.", "ok")
    return redirect(url_for(
        "citizen_report_detail", rid=rid,
        access_token=request.form.get("access_token", ""),
    ))


@app.post("/citizen-report/<rid>/plate-confirmation")
def citizen_report_plate_confirmation(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    access_token = request.form.get("access_token", "")
    if not rep.get("citizen_plate_confirmation_required") or not _has_report_access(
        rep, access_token
    ):
        abort(404)
    if rep.get("status") != "done":
        abort(409, description="The report must finish AI analysis before plate confirmation.")
    if rep.get("citizen_plate_confirmation"):
        flash("Bạn đã xác nhận biển số cho tin báo này.", "ok")
        return redirect(url_for(
            "citizen_report_detail", rid=rid, access_token=access_token
        ))

    status = request.form.get("status", "")
    corrected_plate = request.form.get("corrected_plate", "").strip().upper()
    if status not in ("correct", "incorrect") or len(corrected_plate) > 20:
        abort(400, description="A valid plate confirmation is required.")

    ai = rep.get("ai_verification") or {}
    ai_plate = str(ai.get("plate_detected") or "").strip()
    if status == "correct":
        corrected_plate = ""
        confirmed_plate = ai_plate or None
    else:
        confirmed_plate = corrected_plate or None

    confirmation = {
        "status": status,
        "ai_plate": ai_plate,
        "corrected_plate": corrected_plate or None,
        "confirmed_plate": confirmed_plate,
        "submitted_at": now(),
    }
    store.update("citizen_reports", rid, {
        "citizen_plate_confirmation": confirmation,
    })
    if rep.get("analysis_id"):
        store.update("analyses", rep["analysis_id"], {
            "citizen_plate_confirmation": confirmation,
        })

    from core import notify
    notify.on_citizen_plate_confirmed(rid)
    flash("Đã ghi nhận xác nhận biển số và chuyển tin báo vào mục Mũ bảo hiểm.", "ok")
    return redirect(url_for(
        "citizen_report_detail", rid=rid, access_token=access_token
    ))


@app.post("/citizen-report/<rid>/review")
@local_authority_required
def citizen_report_review(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    decision = request.form.get("decision", "")
    reason = request.form.get("reason", "").strip()
    ai_plate_match = request.form.get("ai_plate_match", "").strip()
    if decision not in ("approved", "rejected", "inconclusive") or not reason or len(reason) > 2000:
        abort(400, description="A valid decision and review reason are required.")
    if rep.get("status") in ("queued", "processing", "error"):
        abort(409, description="The report must finish AI analysis before review.")
    if ai_plate_match not in ("", "correct", "incorrect", "unverifiable"):
        abort(400, description="Choose a valid AI plate verification result.")
    ai_plate = str((rep.get("ai_verification") or {}).get("plate_detected") or "").strip()
    if decision == "approved" and not ai_plate_match:
        abort(400, description="Verify whether the AI plate matches the video before approving.")
    if ai_plate_match in ("correct", "incorrect") and not ai_plate:
        abort(400, description="The AI has no readable plate to compare.")

    reviewed_at = now()
    review = {
        "decision": decision,
        "reason": reason,
        "ai_plate_match": ai_plate_match or None,
        "reviewer": session.get("username"),
        "reviewed_at": reviewed_at,
    }
    audit = list(rep.get("review_history") or [])
    audit.append(review)
    store.update("citizen_reports", rid, {
        "review_status": decision,
        "reviewer": review["reviewer"],
        "reviewed_at": reviewed_at,
        "review_reason": reason,
        "ai_plate_match": review["ai_plate_match"],
        "review_history": audit,
    })
    if rep.get("analysis_id"):
        store.update("analyses", rep["analysis_id"], {
            "review_status": decision,
            "reviewer": review["reviewer"],
            "reviewed_at": reviewed_at,
            "review_reason": reason,
            "ai_plate_match": review["ai_plate_match"],
        })
    flash("Đã lưu quyết định và nhật ký duyệt của cán bộ.", "ok")
    return redirect(url_for("citizen_report_detail", rid=rid, view="authority"))


@app.post("/citizen-report/<rid>/plate")
@local_authority_required
def citizen_report_update_plate(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    needs_plate_recheck = (
        rep.get("review_status") == "approved" and not rep.get("ai_plate_match")
    )
    if rep.get("review_status") in ("approved", "rejected") and not needs_plate_recheck:
        abort(409, description="Plate review is locked after the final staff decision.")
    resolution = request.form.get("resolution", "")
    new_plate = request.form.get("plate", "").strip().upper()
    if resolution not in ("present", "no_plate", "unreadable"):
        abort(400, description="Choose a valid manual plate review result.")
    if resolution == "present" and (not new_plate or len(new_plate) > 20):
        abort(400, description="Enter the verified plate number.")
    if resolution != "present":
        new_plate = ""

    plate_review = {
        "status": resolution,
        "plate": new_plate or None,
        "reviewer": session.get("username"),
        "reviewed_at": now(),
    }
    history = list(rep.get("plate_review_history") or [])
    history.append(plate_review)
    store.update("citizen_reports", rid, {
        "plate_review": plate_review,
        "plate_review_history": history,
    })
    messages = {
        "present": f"Đã xác minh biển số xe: {new_plate}.",
        "no_plate": "Đã xác nhận xe không có biển số.",
        "unreadable": "Đã xác nhận biển số không đọc được.",
    }
    flash(messages[resolution], "ok")
    return redirect(url_for("citizen_report_detail", rid=rid, view="authority"))


@app.route("/api/citizen-report/<rid>")
def api_citizen_report(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    if session.get("role") != "authority" and not _has_report_access(
        rep, request.args.get("access_token", "")
    ):
        abort(404)
    ai = rep.get("ai_verification") or {}
    return jsonify({
        "status": rep["status"],
        "ai_status": rep.get("ai_status"),
        "review_status": rep.get("review_status", "pending"),
        "progress": rep.get("progress", 0),
        "plate_status": ai.get("plate_status"),
        "plate_detected": ai.get("plate_detected"),
        "error": "Không thể xử lý tin báo." if rep.get("status") == "error" else None
    })


@app.route("/citizen-reports")
@local_authority_required
def citizen_reports_list():
    reports = [r for r in store.find("citizen_reports", sort=("created_at", -1), limit=100)]
    return render_template("reports_list.html", reports=reports)


@app.route("/citizen-report/<rid>/pdf")
def citizen_report_pdf_download(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    if rep.get("status") in ("queued", "processing", "error"):
        abort(409, description="The analysis is not ready for a draft report.")
    if session.get("role") != "authority" and not _has_report_access(
        rep, request.args.get("access_token", "")
    ):
        abort(404)
    p = report.citizen_report_pdf(rid)
    return send_from_directory(p.parent, p.name, mimetype="application/pdf", download_name=f"phieu_phan_tich_tinbao_{rid}.pdf")


def _helmet_dashboard_snapshot():
    analyses = []
    for analysis_row in store.find("analyses", sort=("created_at", -1)):
        if analysis_row.get("analysis_type") == "red_light":
            continue
        if analysis_row.get("citizen_plate_confirmation_required"):
            report = store.get(
                "citizen_reports", analysis_row.get("citizen_report_id", "")
            )
            if not report or not report.get("citizen_plate_confirmation"):
                continue
        analyses.append(analysis_row)
        if len(analyses) == 50:
            break
    for a in analyses:
        a["video"] = store.get("videos", a["video_id"]) or {}

    # Thống kê tổng quan phục vụ Dashboard
    all_analyses = store.find("analyses")
    citizen_reports = store.find("citizen_reports")
    completed_helmet_analyses = sum(
        a.get("status") == "done"
        and a.get("analysis_type") not in ("red_light", "citizen_report")
        for a in all_analyses
    )
    completed_traffic_analyses = sum(
        a.get("status") == "done" and a.get("analysis_type") == "red_light"
        for a in all_analyses
    )
    total_citizen_reports = len(citizen_reports)
    reviewed_reports = sum(
        r.get("review_status") in ("approved", "rejected", "inconclusive")
        and bool(r.get("reviewer"))
        and (r.get("review_status") != "approved" or bool(r.get("ai_plate_match")))
        for r in citizen_reports
    )
    review_rate = (
        round(reviewed_reports / total_citizen_reports * 100)
        if total_citizen_reports else None
    )

    stats = {
        "completed_helmet_analyses": completed_helmet_analyses,
        "completed_traffic_analyses": completed_traffic_analyses,
        "total_citizen_reports": total_citizen_reports,
        "reviewed_citizen_reports": reviewed_reports,
        "review_rate": review_rate,
    }

    return analyses, stats


# ---------------- F01 + trang chủ ----------------
@app.route("/")
@local_authority_required
def index():
    analyses, stats = _helmet_dashboard_snapshot()
    return render_template("index.html", analyses=analyses, models=detector.available_models(),
                           conf=config.HELMET_DEFAULT_CONF,
                           stride=config.HELMET_DEFAULT_STRIDE,
                           conf_options=config.HELMET_CONFIDENCE_OPTIONS,
                           stride_options=config.HELMET_STRIDE_OPTIONS,
                           stats=stats)


@app.route("/api/dashboard")
@local_authority_required
def api_dashboard():
    analyses, stats = _helmet_dashboard_snapshot()
    response = jsonify({
        "stats": stats,
        "history_html": render_template("_helmet_history.html", analyses=analyses),
    })
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/traffic")
@local_authority_required
def traffic():
    traffic_sources = json.loads(
        config.TRAFFIC_SOURCES_PATH.read_text(encoding="utf-8")
    )
    available_sources = {}
    for source_id, source in traffic_sources.items():
        active_rows = store.find(
            "traffic_sources", {"source_id": source_id}, limit=1
        )
        active = (
            store.get("videos", active_rows[0].get("active_video_id", ""))
            if active_rows else None
        )
        active_exists = bool(
            active and (config.VIDEO_DIR / active.get("filename", "")).is_file()
        )
        if active_exists or (config.VIDEO_DIR / source["filename"]).is_file():
            available_sources[source_id] = source
    traffic_analyses = store.find(
        "analyses",
        {"analysis_type": "red_light"},
        sort=("created_at", -1),
        limit=50,
    )
    for analysis_row in traffic_analyses:
        analysis_row["video"] = (
            store.get("videos", analysis_row.get("video_id", "")) or {}
        )
    return render_template(
        "traffic_index.html",
        traffic_sources=available_sources,
        traffic_analyses=traffic_analyses,
    )


@app.route("/traffic-source/<source_id>", methods=["GET"])
@local_authority_required
def traffic_source(source_id):
    source = _traffic_source(source_id)
    video = _register_traffic_source(source_id, source)
    return render_template(
        "traffic_source.html",
        source=source,
        source_id=source_id,
        video=video,
        lane_definitions=traffic_signal.LANE_DEFINITIONS,
        movement_labels=traffic_signal.MOVEMENTS,
        saved_calibration=video.get("traffic_config"),
        traffic_default_confidence=config.TRAFFIC_DEFAULT_CONFIDENCE,
        traffic_default_motorcycle_confidence=(
            config.TRAFFIC_DEFAULT_MOTORCYCLE_CONFIDENCE
        ),
        traffic_default_stride=config.TRAFFIC_DEFAULT_STRIDE,
        traffic_image_size=config.TRAFFIC_IMAGE_SIZE,
    )


@app.post("/traffic-source/<source_id>/replace-video")
@local_authority_required
def replace_traffic_video(source_id):
    source = _traffic_source(source_id)
    f = request.files.get("video")
    if not f or not f.filename:
        flash("Chọn video mới để thay video camera hiện tại.", "err")
        return redirect(url_for("traffic_source", source_id=source_id))
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        flash(f"Định dạng {ext} không hỗ trợ ({', '.join(sorted(ALLOWED))}).", "err")
        return redirect(url_for("traffic_source", source_id=source_id))

    previous = _register_traffic_source(source_id, source)
    filename = f"traffic_{uuid.uuid4().hex[:12]}{ext}"
    try:
        _save_uploaded_video(f, filename)
    except ValueError as exc:
        flash(str(exc), "err")
        return redirect(url_for("traffic_source", source_id=source_id))
    video = store.insert("videos", {
        "source_id": source_id,
        "original_name": f.filename,
        "filename": filename,
        "source": "traffic_upload",
        "source_url": source.get("url"),
        "source_label": source["title"],
        "keep_source": True,
        "traffic_config": previous.get("traffic_config"),
        "created_at": now(),
    })
    source_rows = store.find("traffic_sources", {"source_id": source_id}, limit=1)
    if not source_rows:
        raise RuntimeError(f"Traffic source {source_id} was not registered.")
    store.update("traffic_sources", source_rows[0]["_id"], {
        "active_video_id": video["_id"],
    })
    flash(
        "Đã thay video. Hiệu chỉnh camera hiện có được giữ lại; "
        "hãy chụp khung hình và hiệu chỉnh lại nếu góc quay khác.",
        "ok",
    )
    return redirect(url_for("traffic_source", source_id=source_id))


@app.post("/traffic-source/<source_id>/analyze")
@local_authority_required
def analyze_traffic_source(source_id):
    source = _traffic_source(source_id)
    video = _register_traffic_source(source_id, source)
    try:
        calibration = traffic_signal.validate_traffic_config(
            json.loads(request.form.get("traffic_config", ""))
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        flash(f"Hiệu chỉnh camera chưa hợp lệ: {exc}", "err")
        return redirect(url_for("traffic_source", source_id=source_id))

    conf = config.TRAFFIC_DEFAULT_CONFIDENCE
    motorcycle_conf = config.TRAFFIC_DEFAULT_MOTORCYCLE_CONFIDENCE
    stride = config.TRAFFIC_DEFAULT_STRIDE
    store.update("videos", video["_id"], {
        "traffic_config": calibration,
        "traffic_config_updated_at": now(),
    })
    analysis = store.insert("analyses", {
        "video_id": video["_id"],
        "analysis_type": "red_light",
        "source_id": source_id,
        "source_label": source["title"],
        "source_url": source["url"],
        "model": "traffic",
        "conf": conf,
        "motorcycle_conf": motorcycle_conf,
        "imgsz": config.TRAFFIC_IMAGE_SIZE,
        "stride": stride,
        "traffic_config": calibration,
        "status": "queued",
        "review_status": "pending",
        "progress": 0,
        "violations": 0,
        "traffic_violations": 0,
        "lane_violations": 0,
        "created_at": now(),
    })
    pool.submit(pipeline.analyze_video, analysis["_id"])
    return redirect(url_for("analysis", aid=analysis["_id"]))


@app.post("/upload")
@local_authority_required
def upload():
    f = request.files.get("video")
    if not f or not f.filename:
        flash("Chưa chọn video.", "err")
        return redirect(url_for("index"))
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        flash(f"Định dạng {ext} không hỗ trợ ({', '.join(sorted(ALLOWED))}).", "err")
        return redirect(url_for("index"))
    try:
        conf = float(request.form.get("conf", config.HELMET_DEFAULT_CONF))
        stride = int(request.form.get("stride", config.HELMET_DEFAULT_STRIDE))
    except (TypeError, ValueError):
        flash("Ngưỡng conf hoặc N không hợp lệ.", "err")
        return redirect(url_for("index"))
    if (conf not in config.HELMET_CONFIDENCE_OPTIONS
            or stride not in config.HELMET_STRIDE_OPTIONS):
        flash("Chọn conf và N trong các giá trị được hỗ trợ.", "err")
        return redirect(url_for("index"))
    source_url = request.form.get("source_url", "").strip()
    if source_url:
        parsed_url = urlsplit(source_url)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
            flash("Đường dẫn nguồn video phải là URL http hoặc https hợp lệ.", "err")
            return redirect(url_for("index"))
    name = f"{uuid.uuid4().hex[:12]}{ext}"
    try:
        _save_uploaded_video(f, name)
    except ValueError as exc:
        flash(str(exc), "err")
        return redirect(url_for("index"))
    mode = config.DETECT_MODE
    v = store.insert("videos", {"original_name": f.filename, "filename": name, "source": "upload",
                                "source_url": source_url or None, "created_at": now()})
    a = store.insert("analyses", {"video_id": v["_id"], "model": mode, "conf": conf, "stride": stride,
                                  "source_label": "Tải video lên",
                                  "status": "queued", "review_status": "pending",
                                  "progress": 0, "violations": 0, "created_at": now()})
    pool.submit(pipeline.analyze_video, a["_id"])
    return redirect(url_for("analysis", aid=a["_id"]))


# ---------------- F06 xem kết quả ----------------
@app.route("/analysis/<aid>")
@local_authority_required
def analysis(aid):
    a = store.get("analyses", aid) or abort(404)
    if a.get("citizen_report_id"):
        citizen_report = store.get("citizen_reports", a["citizen_report_id"]) or abort(404)
        if (citizen_report.get("citizen_plate_confirmation_required")
                and not citizen_report.get("citizen_plate_confirmation")):
            flash("Tin báo đang chờ người gửi xác nhận biển số.", "warning")
            return redirect(url_for("citizen_reports_list"))
        return redirect(url_for(
            "citizen_report_detail", rid=a["citizen_report_id"], view="authority"
        ))
    v = store.get("videos", a["video_id"]) or {}
    vios = store.find("violations", {"analysis_id": aid}, sort=("index", 1))
    return render_template("analysis.html", a=a, v=v, vios=vios)


@app.post("/analysis/<aid>/review")
@local_authority_required
def review_analysis(aid):
    a = store.get("analyses", aid) or abort(404)
    if a.get("status") != "done":
        abort(409, description="Only completed analyses can be reviewed.")
    decision = request.form.get("decision", "")
    reason = request.form.get("reason", "").strip()
    if decision not in ("approved", "rejected", "inconclusive") or not reason or len(reason) > 2000:
        abort(400, description="A valid decision and review reason are required.")
    if a.get("analysis_type") == "red_light":
        pending_events = [
            event
            for event in (a.get("traffic_events") or []) + (a.get("lane_events") or [])
            if event.get("review_status") not in ("confirmed", "dismissed")
        ]
        if pending_events:
            abort(409, description="Review every flagged traffic event before saving the final decision.")
    review = {
        "decision": decision,
        "reason": reason,
        "reviewer": session.get("username"),
        "reviewed_at": now(),
    }
    history = list(a.get("review_history") or [])
    history.append(review)
    store.update("analyses", aid, {
        "review_status": decision,
        "reviewer": review["reviewer"],
        "reviewed_at": review["reviewed_at"],
        "review_reason": reason,
        "review_history": history,
    })
    flash("Đã lưu quyết định và nhật ký xem xét.", "ok")
    return redirect(url_for("analysis", aid=aid))


@app.post("/analysis/<aid>/traffic-events/review")
@local_authority_required
def review_traffic_events(aid):
    a = store.get("analyses", aid) or abort(404)
    if a.get("status") != "done" or a.get("analysis_type") != "red_light":
        abort(409, description="Only completed traffic analyses can have event reviews.")

    traffic_events = list(a.get("traffic_events") or [])
    lane_events = list(a.get("lane_events") or [])
    all_events = [
        ("red_light", event) for event in traffic_events
    ] + [
        ("wrong_lane", event) for event in lane_events
    ]
    if not all_events:
        abort(409, description="There are no traffic events to review.")

    decisions = []
    for event_type, event in all_events:
        event_index = event.get("index")
        if not isinstance(event_index, int) or event_index < 1:
            abort(409, description="A traffic event has an invalid index.")
        decision = request.form.get(f"{event_type}_{event_index}", "confirmed")
        if decision not in ("confirmed", "dismissed"):
            abort(400, description="Invalid traffic event review choice.")
        decisions.append((event, decision))

    reviewed_at = now()
    reviewer = session.get("username")
    for event, decision in decisions:
        review_entry = {
            "decision": decision,
            "reviewer": reviewer,
            "reviewed_at": reviewed_at,
        }
        history = list(event.get("review_history") or [])
        history.append(review_entry)
        event.update({
            "review_status": decision,
            "reviewer": reviewer,
            "reviewed_at": reviewed_at,
            "review_history": history,
        })

    confirmed_count = sum(
        event["review_status"] == "confirmed" for _, event in all_events
    )
    dismissed_count = len(all_events) - confirmed_count
    store.update("analyses", aid, {
        "traffic_events": traffic_events,
        "lane_events": lane_events,
        "traffic_confirmed_violations": confirmed_count,
        "traffic_dismissed_events": dismissed_count,
        "traffic_pending_reviews": 0,
    })
    flash(f"Đã lưu xác nhận cho {len(all_events)} sự kiện AI.", "ok")
    return redirect(url_for("analysis", aid=aid))


@app.route("/api/analysis/<aid>")
@local_authority_required
def api_analysis(aid):
    a = store.get("analyses", aid) or abort(404)
    vios = store.find("violations", {"analysis_id": aid}, sort=("index", 1))
    return jsonify({
        "status": a["status"],
        "progress": a.get("progress", 0),
        "violations": len(vios),
        "traffic_violations": a.get("traffic_violations", 0),
        "lane_violations": a.get("lane_violations", 0),
        "error": a.get("error")
    })


@app.route("/media/<path:rel>")
def media(rel):
    if session.get("role") != "authority":
        token = request.args.get("access_token", "")
        permitted = any(
            _has_report_access(report_row, token)
            and _public_report_media_allowed(report_row, rel)
            for report_row in store.find("citizen_reports")
        )
        if not permitted:
            abort(404)
    # send_from_directory hỗ trợ Range -> tua video được
    return send_from_directory(config.DATA_DIR, rel, conditional=True)


@app.post("/violation/<vid>/plate")
@local_authority_required
def edit_plate(vid):
    x = store.get("violations", vid) or abort(404)
    store.update("violations", vid, {"plate": request.form.get("plate", "").strip().upper(), "plate_edited": True})
    return redirect(url_for("analysis", aid=x["analysis_id"]) + f"#v{x['index']}")


@app.post("/analysis/<aid>/delete")
@local_authority_required
def delete_analysis(aid):
    a = store.get("analyses", aid)
    if not a:
        flash("Mục phân tích đã được xóa hoặc không còn tồn tại.", "ok")
        return redirect(url_for("index"))
    v = store.get("videos", a.get("video_id", "")) or {}
    store.delete("violations", {"analysis_id": aid})
    store.delete("analyses", {"_id": aid})
    if (v.get("filename") and not v.get("keep_source")
            and not a.get("citizen_report_id")):
        try:
            (config.VIDEO_DIR / v["filename"]).unlink(missing_ok=True)
        except Exception:
            pass
    import shutil
    try:
        shutil.rmtree(config.EVIDENCE_DIR / aid, ignore_errors=True)
    except Exception:
        pass
    try:
        (config.ANNOTATED_DIR / f"{aid}.mp4").unlink(missing_ok=True)
    except Exception:
        pass
    flash("Đã xoá lần phân tích.", "ok")
    if a.get("analysis_type") == "red_light":
        return redirect(url_for("traffic"))
    return redirect(url_for("index"))


@app.post("/citizen-report/<rid>/delete")
@local_authority_required
def delete_citizen_report(rid):
    r = store.get("citizen_reports", rid) or abort(404)
    import shutil

    if r.get("status") in ("queued", "processing"):
        flash("Không thể xóa tin báo khi đang được xử lý.", "err")
        return redirect(url_for("citizen_reports_list"))

    if Path(rid).name != rid or rid in (".", ".."):
        abort(400, description="Invalid report identifier.")

    analysis_rows = store.find("analyses")
    linked_analyses = [
        row for row in analysis_rows
        if row.get("_id") == r.get("analysis_id")
        or row.get("citizen_report_id") == rid
        or (
            r.get("video_id")
            and row.get("video_id") == r["video_id"]
            and row.get("analysis_type") == "citizen_report"
        )
    ]
    linked_analysis_ids = {row["_id"] for row in linked_analyses}
    video_ids = {
        row.get("video_id") for row in linked_analyses if row.get("video_id")
    }
    if r.get("video_id"):
        video_ids.add(r["video_id"])

    other_reports = [
        row for row in store.find("citizen_reports") if row.get("_id") != rid
    ]
    other_analysis_video_ids = {
        row.get("video_id") for row in analysis_rows
        if row.get("_id") not in linked_analysis_ids and row.get("video_id")
    }
    other_report_video_ids = {
        row.get("video_id") for row in other_reports if row.get("video_id")
    }
    other_report_filenames = {
        row.get("video_filename") for row in other_reports if row.get("video_filename")
    }
    active_sources = store.find("traffic_sources")
    active_video_ids = {
        row.get("active_video_id") for row in active_sources if row.get("active_video_id")
    }
    active_filenames = {
        row.get("filename") for row in active_sources if row.get("filename")
    }

    candidate_videos = [
        row for row in store.find("videos")
        if row.get("_id") in video_ids
        or (
            r.get("video_filename")
            and row.get("filename") == r["video_filename"]
        )
    ]
    protected_video_ids = (
        other_analysis_video_ids | other_report_video_ids | active_video_ids
    )
    removable_video_ids = {
        row["_id"] for row in candidate_videos
        if row.get("_id") not in protected_video_ids
        and row.get("filename") not in (other_report_filenames | active_filenames)
    }
    protected_video_filenames = {
        row.get("filename") for row in candidate_videos
        if row.get("_id") in protected_video_ids and row.get("filename")
    }
    removable_filenames = {
        row.get("filename") for row in candidate_videos
        if row.get("_id") in removable_video_ids and row.get("filename")
    }
    removable_filenames.difference_update(
        protected_video_filenames | other_report_filenames | active_filenames
    )
    if (
        r.get("video_filename")
        and r["video_filename"] not in other_report_filenames
        and r["video_filename"] not in active_filenames
        and not (video_ids & protected_video_ids)
    ):
        removable_filenames.add(r["video_filename"])

    data_root = config.DATA_DIR.resolve()
    video_root = config.VIDEO_DIR.resolve()
    files_to_remove = set()
    for name in removable_filenames:
        video_path = (video_root / name).resolve()
        if video_root not in video_path.parents:
            abort(400, description="Unsafe report video path.")
        files_to_remove.add(video_path)
    ai_result = r.get("ai_verification") or {}
    artifact_paths = []

    def collect_artifact_paths(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ("annotated_video", "evidence_image", "plate_crop_image", "image"):
                    if isinstance(child, str) and child:
                        artifact_paths.append(child)
                else:
                    collect_artifact_paths(child)
        elif isinstance(value, list):
            for child in value:
                collect_artifact_paths(child)

    collect_artifact_paths(ai_result)
    for relative_path in artifact_paths:
        artifact = (data_root / relative_path).resolve()
        if data_root not in artifact.parents:
            abort(400, description="Unsafe report artifact path.")
        files_to_remove.add(artifact)

    files_to_remove.update({
        config.ANNOTATED_DIR / f"rep_{rid}.mp4",
        config.ANNOTATED_DIR / f"rep_{rid}_raw.mp4",
        config.REPORT_DIR / f"phieu_phan_tich_tinbao_{rid}.pdf",
    })
    for path in files_to_remove:
        if path.exists():
            path.unlink()

    evidence_root = (config.EVIDENCE_DIR / "reports").resolve()
    evidence_dir = (evidence_root / rid).resolve()
    if evidence_dir.parent != evidence_root:
        abort(400, description="Invalid report evidence path.")
    if evidence_dir.exists():
        shutil.rmtree(evidence_dir)

    for analysis_id in linked_analysis_ids:
        store.delete("violations", {"analysis_id": analysis_id})
        store.delete("notifications", {"analysis_id": analysis_id})
        store.delete("analyses", {"_id": analysis_id})
    for video_id in removable_video_ids:
        store.delete("videos", {"_id": video_id})
    store.delete("citizen_reports", {"_id": rid})
    flash("Đã xoá tin báo phản ánh.", "ok")
    return redirect(url_for("citizen_reports_list"))


# ---------------- F08 PDF ----------------
@app.route("/analysis/<aid>/report.pdf")
@local_authority_required
def analysis_pdf(aid):
    a = store.get("analyses", aid) or abort(404)
    if a.get("status") != "done":
        abort(409, description="The analysis is not ready for a draft report.")
    p = report.analysis_report(aid)
    return send_from_directory(p.parent, p.name, mimetype="application/pdf", download_name=f"phieu_phan_tich_{aid}.pdf")


@app.route("/violation/<vid>/report.pdf")
@local_authority_required
def violation_pdf(vid):
    violation = store.get("violations", vid) or abort(404)
    analysis_row = store.get("analyses", violation.get("analysis_id", "")) or abort(404)
    if analysis_row.get("status") != "done":
        abort(409, description="The analysis is not ready for a draft report.")
    p = report.violation_report(vid)
    return send_from_directory(p.parent, p.name, mimetype="application/pdf", download_name=f"phieu_phan_tich_{vid}.pdf")


# ---------------- F09 email + thông báo ----------------
@app.post("/analysis/<aid>/email")
@local_authority_required
def email_analysis(aid):
    store.get("analyses", aid) or abort(404)
    to = [x.strip() for x in request.form.get("to", "").replace(";", ",").split(",") if x.strip()] or config.MAIL_TO
    if not to:
        flash("Nhập địa chỉ email hoặc cấu hình MAIL_TO trong .env.", "err")
    else:
        try:
            notify.email_analysis(aid, to)
            notify.add_notification("email", f"Đã gửi báo cáo email tới {', '.join(to)}.", aid)
            flash(f"Đã gửi email tới {', '.join(to)}.", "ok")
        except Exception as e:  # noqa
            flash(f"Gửi email thất bại: {e}", "err")
    return redirect(url_for("analysis", aid=aid))


@app.route("/notifications")
@local_authority_required
def notifications():
    rows = store.find("notifications", sort=("created_at", -1), limit=100)
    for r in rows:
        if not r["read"]:
            store.update("notifications", r["_id"], {"read": True})
    return render_template("notifications.html", rows=rows)


@app.route("/api/unread")
@local_authority_required
def api_unread():
    return jsonify({"unread": len(store.find("notifications", {"read": False}))})


if __name__ == "__main__":
    print(f"Lưu trữ: {store.kind} | Model: {detector.available_models()}")
    app.run(host=config.env("HOST", "127.0.0.1"), port=int(config.env("PORT", 5000)), threaded=True, debug=False)
