"""Hệ thống phát hiện người điều khiển xe máy không đội mũ bảo hiểm + nhận diện biển số.
Chạy:  python app.py   ->  http://localhost:5000"""
import sys
from pathlib import Path

_app_dir = Path(__file__).resolve().parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)

import config
from core import citizen_pipeline, detector, notify, pipeline, report
from core.live import live
from core.store import store, now

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
pool = ThreadPoolExecutor(max_workers=2)  # xử lý đa luồng để không bị nghẽn hàng đợi

ALLOWED = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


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
    return {"unread": unread, "db_kind": store.kind, "mail_ok": notify.email_configured()}


# ---------------- Cổng tiếp nhận tin báo người dân ----------------
@app.route("/citizen-report", methods=["GET", "POST"])
def citizen_report():
    if request.method == "GET":
        return render_template("citizen_report.html",
                               stride=config.DEFAULT_STRIDE)

    f = request.files.get("video")
    if not f or not f.filename:
        flash("Vui lòng chọn tệp video ngắn bằng chứng.", "err")
        return redirect(url_for("citizen_report"))

    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        flash(f"Định dạng tệp {ext} không hỗ trợ ({', '.join(sorted(ALLOWED))}).", "err")
        return redirect(url_for("citizen_report"))

    name = f"rep_{uuid.uuid4().hex[:12]}{ext}"
    f.save(config.VIDEO_DIR / name)

    valid_modes = list(config.MODEL_PATHS.keys()) + ["both", "ensemble"]
    mode = request.form.get("model", "both")
    if mode not in valid_modes:
        mode = "both"
    conf = min(0.95, max(0.05, float(request.form.get("conf", 0.8))))
    stride = min(10, max(1, int(request.form.get("stride", config.DEFAULT_STRIDE))))

    reporter_name = request.form.get("reporter_name", "").strip() or "Người báo tin"
    reporter_phone = request.form.get("reporter_phone", "").strip()
    reporter_email = request.form.get("reporter_email", "").strip()
    suspect_name = request.form.get("suspect_name", "").strip() or "Người điều khiển phương tiện"
    reported_vehicle = request.form.get("reported_vehicle", "").strip() or "Xe máy"
    reported_plate = request.form.get("reported_plate", "").strip().upper()

    rep = store.insert("citizen_reports", {
        "reporter_name": reporter_name,
        "reporter_phone": reporter_phone,
        "reporter_email": reporter_email,
        "suspect_name": suspect_name,
        "reported_vehicle": reported_vehicle,
        "reported_plate": reported_plate,
        "original_video_name": f.filename,
        "video_filename": name,
        "model": mode,
        "conf": conf,
        "stride": stride,
        "status": "queued",
        "progress": 0,
        "created_at": now()
    })

    pool.submit(citizen_pipeline.verify_citizen_report, rep["_id"])
    flash(f"Đã tiếp nhận thông tin phản ánh #{rep['_id']}. Hệ thống AI đang tiến hành thẩm định...", "ok")
    return redirect(url_for("citizen_report_detail", rid=rep["_id"]))


@app.route("/citizen-report/<rid>")
def citizen_report_detail(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    ai = rep.get("ai_verification") or {}
    view = request.args.get("view", "citizen")
    return render_template("report_detail.html", r=rep, ai=ai, view=view)


@app.post("/citizen-report/<rid>/feedback")
def citizen_report_feedback(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    status = request.form.get("status", "agree")
    notes = request.form.get("notes", "").strip()
    feedback = {
        "status": status,
        "notes": notes,
        "submitted_at": now()
    }
    store.update("citizen_reports", rid, {"citizen_feedback": feedback})
    flash("Đã ghi nhận ý kiến xác nhận của người báo tin về kết quả AI.", "ok")
    return redirect(url_for("citizen_report_detail", rid=rid, view=request.form.get("view", "citizen")))


@app.post("/citizen-report/<rid>/plate")
def citizen_report_update_plate(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    new_plate = request.form.get("plate", "").strip().upper()
    ai = rep.get("ai_verification") or {}
    ai["plate_detected"] = new_plate
    ai["plate_status"] = "VERIFIED_MANUAL"
    ai["plate_details"] = f"Cán bộ giám sát giao thông đã xác minh nghiệp vụ và cập nhật biển số: {new_plate}"
    store.update("citizen_reports", rid, {"ai_verification": ai})
    flash(f"Đã cập nhật biển số xe xác minh: {new_plate}", "ok")
    return redirect(url_for("citizen_report_detail", rid=rid, view="authority"))


@app.route("/api/citizen-report/<rid>")
def api_citizen_report(rid):
    rep = store.get("citizen_reports", rid) or abort(404)
    ai = rep.get("ai_verification") or {}
    return jsonify({
        "status": rep["status"],
        "progress": rep.get("progress", 0),
        "plate_status": ai.get("plate_status"),
        "plate_detected": ai.get("plate_detected"),
        "error": rep.get("error")
    })


@app.route("/citizen-reports")
def citizen_reports_list():
    reports = [r for r in store.find("citizen_reports", sort=("created_at", -1), limit=100)]
    return render_template("reports_list.html", reports=reports)


@app.route("/citizen-report/<rid>/pdf")
def citizen_report_pdf_download(rid):
    store.get("citizen_reports", rid) or abort(404)
    p = report.citizen_report_pdf(rid)
    return send_from_directory(p.parent, p.name, mimetype="application/pdf", download_name=f"xacminh_tinbao_{rid}.pdf")


# ---------------- F01 + trang chủ ----------------
@app.route("/")
def index():
    analyses = [a for a in store.find("analyses", sort=("created_at", -1), limit=50)]
    for a in analyses:
        a["video"] = store.get("videos", a["video_id"]) or {}

    # Thống kê tổng quan phục vụ Dashboard
    all_analyses = store.find("analyses")
    citizen_reports = store.find("citizen_reports")
    total_analyses = len(all_analyses)
    total_violations = sum(a.get("violations", 0) for a in all_analyses)
    total_citizen_reports = len(citizen_reports)
    verified_citizen_violations = len([r for r in citizen_reports if r.get("status") == "verified_violation"])
    total_system_violations = total_violations + verified_citizen_violations
    processed_reports = len([r for r in citizen_reports if r.get("status") in ("verified_violation", "rejected_no_violation")])
    audit_rate = int((processed_reports / total_citizen_reports * 100)) if total_citizen_reports else 100

    stats = {
        "total_analyses": total_analyses,
        "total_system_violations": total_system_violations,
        "total_citizen_reports": total_citizen_reports,
        "verified_citizen_violations": verified_citizen_violations,
        "audit_rate": audit_rate
    }

    return render_template("index.html", analyses=analyses, models=detector.available_models(),
                           conf=config.DEFAULT_CONF, stride=config.DEFAULT_STRIDE, stats=stats)


@app.post("/upload")
def upload():
    f = request.files.get("video")
    if not f or not f.filename:
        flash("Chưa chọn video.", "err")
        return redirect(url_for("index"))
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        flash(f"Định dạng {ext} không hỗ trợ ({', '.join(sorted(ALLOWED))}).", "err")
        return redirect(url_for("index"))
    name = f"{uuid.uuid4().hex[:12]}{ext}"
    f.save(config.VIDEO_DIR / name)
    valid_modes = list(config.MODEL_PATHS.keys()) + ["both", "ensemble"]
    mode = request.form.get("model", "both")
    if mode not in valid_modes:
        mode = "both"
    conf = min(0.95, max(0.05, float(request.form.get("conf", config.DEFAULT_CONF))))
    stride = min(30, max(1, int(request.form.get("stride", config.DEFAULT_STRIDE))))
    v = store.insert("videos", {"original_name": f.filename, "filename": name, "source": "upload", "created_at": now()})
    a = store.insert("analyses", {"video_id": v["_id"], "model": mode, "conf": conf, "stride": stride,
                                  "status": "queued", "progress": 0, "violations": 0, "created_at": now()})
    pool.submit(pipeline.analyze_video, a["_id"])
    return redirect(url_for("analysis", aid=a["_id"]))


# ---------------- F06 xem kết quả ----------------
@app.route("/analysis/<aid>")
def analysis(aid):
    a = store.get("analyses", aid) or abort(404)
    v = store.get("videos", a["video_id"]) or {}
    vios = store.find("violations", {"analysis_id": aid}, sort=("index", 1))
    return render_template("analysis.html", a=a, v=v, vios=vios)


@app.route("/api/analysis/<aid>")
def api_analysis(aid):
    a = store.get("analyses", aid) or abort(404)
    vios = store.find("violations", {"analysis_id": aid}, sort=("index", 1))
    return jsonify({"status": a["status"], "progress": a.get("progress", 0), "violations": len(vios), "error": a.get("error")})


@app.route("/media/<path:rel>")
def media(rel):
    # send_from_directory hỗ trợ Range -> tua video được
    return send_from_directory(config.DATA_DIR, rel, conditional=True)


@app.post("/violation/<vid>/plate")
def edit_plate(vid):
    x = store.get("violations", vid) or abort(404)
    store.update("violations", vid, {"plate": request.form.get("plate", "").strip().upper(), "plate_edited": True})
    return redirect(url_for("analysis", aid=x["analysis_id"]) + f"#v{x['index']}")


@app.post("/analysis/<aid>/delete")
def delete_analysis(aid):
    a = store.get("analyses", aid) or abort(404)
    v = store.get("videos", a.get("video_id", "")) or {}
    store.delete("violations", {"analysis_id": aid})
    store.delete("analyses", {"_id": aid})
    if v.get("filename"):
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
    return redirect(url_for("index"))


@app.post("/citizen-report/<rid>/delete")
def delete_citizen_report(rid):
    r = store.get("citizen_reports", rid) or abort(404)
    store.delete("citizen_reports", {"_id": rid})
    if r.get("video_filename"):
        try:
            (config.VIDEO_DIR / r["video_filename"]).unlink(missing_ok=True)
        except Exception:
            pass
    import shutil
    try:
        shutil.rmtree(config.EVIDENCE_DIR / "reports" / rid, ignore_errors=True)
    except Exception:
        pass
    try:
        (config.ANNOTATED_DIR / f"rep_{rid}.mp4").unlink(missing_ok=True)
        (config.ANNOTATED_DIR / f"rep_{rid}_raw.mp4").unlink(missing_ok=True)
    except Exception:
        pass
    flash("Đã xoá tin báo phản ánh.", "ok")
    return redirect(url_for("citizen_reports_list"))


# ---------------- F08 PDF ----------------
@app.route("/analysis/<aid>/report.pdf")
def analysis_pdf(aid):
    store.get("analyses", aid) or abort(404)
    p = report.analysis_report(aid)
    return send_from_directory(p.parent, p.name, mimetype="application/pdf", download_name=f"bienban_{aid}.pdf")


@app.route("/violation/<vid>/report.pdf")
def violation_pdf(vid):
    store.get("violations", vid) or abort(404)
    p = report.violation_report(vid)
    return send_from_directory(p.parent, p.name, mimetype="application/pdf", download_name=f"bienban_{vid}.pdf")


# ---------------- F09 email + thông báo ----------------
@app.post("/analysis/<aid>/email")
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
def notifications():
    rows = store.find("notifications", sort=("created_at", -1), limit=100)
    for r in rows:
        if not r["read"]:
            store.update("notifications", r["_id"], {"read": True})
    return render_template("notifications.html", rows=rows)


@app.route("/api/unread")
def api_unread():
    return jsonify({"unread": len(store.find("notifications", {"read": False}))})


# ---------------- F10 camera trực tiếp ----------------
@app.route("/live")
def live_page():
    return render_template("live.html", models=detector.available_models(), conf=config.DEFAULT_CONF,
                           stride=config.DEFAULT_STRIDE)


@app.post("/live/start")
def live_start():
    try:
        live.start(request.form.get("source", "0"), request.form.get("model", "best"),
                   float(request.form.get("conf", config.DEFAULT_CONF)), int(request.form.get("stride", config.DEFAULT_STRIDE)))
    except Exception as e:  # noqa
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": True})


@app.post("/live/stop")
def live_stop():
    live.stop()
    return jsonify({"ok": True})


@app.route("/live/stream")
def live_stream():
    return Response(live.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/live/status")
def live_status():
    s = live.status()
    s["items"] = []
    if s["analysis_id"]:
        s["items"] = [{"index": x["index"], "plate": x.get("plate"), "image": x["image"], "time": x["time_sec"]}
                      for x in store.find("violations", {"analysis_id": s["analysis_id"]}, sort=("index", -1), limit=20)]
    return jsonify(s)


if __name__ == "__main__":
    print(f"Lưu trữ: {store.kind} | Model: {detector.available_models()}")
    app.run(host="0.0.0.0", port=int(config.env("PORT", 5000)), threaded=True, debug=False)
