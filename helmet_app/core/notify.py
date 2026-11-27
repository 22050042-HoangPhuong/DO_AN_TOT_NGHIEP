"""F09 - Thông báo trong ứng dụng + gửi email báo cáo."""
import smtplib
import threading
from email.message import EmailMessage

import config
from core.store import store, now


def add_notification(kind, message, analysis_id=None):
    store.insert("notifications", {"kind": kind, "message": message, "analysis_id": analysis_id,
                                   "read": False, "created_at": now()})


def email_configured():
    return bool(config.SMTP_HOST and config.MAIL_FROM)


def send_email(recipients, subject, body, attachments=()):
    if not email_configured():
        raise RuntimeError("Chưa cấu hình SMTP (xem .env.example)")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = config.MAIL_FROM, ", ".join(recipients), subject
    msg.set_content(body)
    for p in attachments:
        msg.add_attachment(p.read_bytes(), maintype="application", subtype="pdf", filename=p.name)
    with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=30) as s:
        s.starttls()
        if config.SMTP_USER:
            s.login(config.SMTP_USER, config.SMTP_PASS)
        s.send_message(msg)


def email_analysis(analysis_id, recipients):
    from core import report
    a = store.get("analyses", analysis_id)
    v = store.get("videos", a["video_id"])
    pdf = report.analysis_report(analysis_id)
    body = (f"Hệ thống đã phân tích xong video: {v['original_name']}\n"
            f"Số trường hợp nghi ngờ không đội mũ bảo hiểm: {a.get('violations', 0)}\n\n"
            f"Biên bản PDF được đính kèm. Đây là kết quả tự động, cần cán bộ xác minh.")
    send_email(recipients, f"[Giám sát mũ bảo hiểm] Kết quả phân tích: {v['original_name']}", body, [pdf])


def on_analysis_done(analysis_id):
    a = store.get("analyses", analysis_id)
    v = store.get("videos", a["video_id"])
    n = a.get("violations", 0)
    add_notification("done", f"Đã phân tích xong '{v['original_name']}': {n} trường hợp nghi ngờ.", analysis_id)
    if config.AUTO_EMAIL and config.MAIL_TO and email_configured():
        def _go():
            try:
                email_analysis(analysis_id, config.MAIL_TO)
                add_notification("email", f"Đã gửi báo cáo email tới {', '.join(config.MAIL_TO)}.", analysis_id)
            except Exception as e:  # noqa
                add_notification("error", f"Gửi email thất bại: {e}", analysis_id)
        threading.Thread(target=_go, daemon=True).start()
