"""Xuất phiếu phân tích dự thảo PDF (hỗ trợ tiếng Việt bằng font DejaVu)."""
from html import escape
import time
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak

import config
from core.store import store

pdfmetrics.registerFont(TTFont("VN", str(config.BASE_DIR / "fonts" / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("VN-B", str(config.BASE_DIR / "fonts" / "DejaVuSans-Bold.ttf")))

H1 = ParagraphStyle("h1", fontName="VN-B", fontSize=15, leading=20, spaceAfter=6)
H2 = ParagraphStyle("h2", fontName="VN-B", fontSize=11, leading=15, spaceBefore=8, spaceAfter=4)
P = ParagraphStyle("p", fontName="VN", fontSize=9.5, leading=13)
SM = ParagraphStyle("sm", fontName="VN", fontSize=8, leading=11, textColor=colors.grey)


def _fmt_time(sec):
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def _fmt_dt(ts):
    return time.strftime("%d/%m/%Y %H:%M:%S", time.localtime(ts)) if ts else "-"


def _ai_status_label(status):
    return {
        "needs_review": "AI đề xuất cán bộ xem lại",
        "inconclusive": "AI chưa đủ căn cứ",
        "pending": "Đang chờ xử lý",
        "verified_violation": "Kết quả AI cũ — cần cán bộ xem lại",
        "rejected_no_violation": "Kết quả AI cũ — chưa đủ căn cứ",
        "done": "Đã phân tích",
        "error": "Không thể phân tích",
    }.get(status, str(status or "-"))


def _review_status_label(status):
    return {
        "pending": "Chờ cán bộ xem xét",
        "approved": "Cán bộ đã duyệt",
        "rejected": "Cán bộ đã bác bỏ",
        "inconclusive": "Cán bộ ghi nhận chưa đủ căn cứ",
    }.get(status, str(status or "-"))


def _img(rel, width):
    p = config.DATA_DIR / rel if rel else None
    if p and p.exists():
        from PIL import Image as PI
        w, h = PI.open(p).size
        return Image(str(p), width=width, height=width * h / w)
    return Paragraph("(không có ảnh)", SM)


def _case_block(v, video_name, st):
    st.append(Paragraph(f"Track AI gắn cờ #{v['index']} - {escape(v['violation_type'])}", H2))
    seen_str = f"{_fmt_time(v.get('first_seen_sec', v['time_sec']))} - {_fmt_time(v.get('last_seen_sec', v['time_sec']))}" if v.get("first_seen_sec") else _fmt_time(v["time_sec"])
    dur_str = f"{v.get('duration_sec', 0)}s ({v.get('total_hits', v.get('hits', 1))} frames)"
    info = [
        ["Biển số nhận diện", v.get("plate") or "Không đọc được", "Độ tin cậy AI", f"{v['conf']:.0%}"],
        ["Khoảng thời gian trong video", seen_str, "Thời lượng xuất hiện", dur_str],
        ["Video nguồn", Paragraph(escape(str(video_name)), P), "Thời điểm rõ nhất", _fmt_time(v["time_sec"])],
    ]
    t = Table(info, colWidths=[4.2 * cm, 4.6 * cm, 3.8 * cm, 4.4 * cm])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "VN", 9), ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke), ("BACKGROUND", (2, 0), (2, -1), colors.whitesmoke),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    st += [t, Spacer(1, 6)]
    row = [[_img(v["image"], 10.5 * cm), _img(v.get("plate_image"), 5 * cm)]]
    imgs = Table(row, colWidths=[11 * cm, 5.6 * cm])
    imgs.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    st.append(imgs)

    # Hiển thị các góc chụp bằng chứng trích xuất của đối tượng này
    snaps = v.get("snapshots") or []
    if len(snaps) > 1:
        st += [Spacer(1, 6), Paragraph(f"Các góc chụp trích xuất khác của đối tượng #{v['index']}:", P)]
        sub_items = []
        for s in snaps[:4]:
            sub_items.append(Table([
                [_img(s["image"], 7.8 * cm)],
                [Paragraph(f"<b>{_fmt_time(s['time_sec'])}</b> - {s.get('label', '')}", SM)]
            ], colWidths=[8.0 * cm]))
        grid_rows = []
        for i in range(0, len(sub_items), 2):
            c1 = sub_items[i]
            c2 = sub_items[i+1] if i+1 < len(sub_items) else ""
            grid_rows.append([c1, c2])
        if grid_rows:
            st.append(Table(grid_rows, colWidths=[8.5 * cm, 8.5 * cm]))


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("VN", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "Kết quả do hệ thống AI tự động ghi nhận - chỉ là trường hợp NGHI NGỜ, cần cán bộ xác minh.")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Trang {doc.page}")
    canvas.restoreState()


def analysis_report(analysis_id):
    a = store.get("analyses", analysis_id)
    v = store.get("videos", a["video_id"])
    vios = store.find("violations", {"analysis_id": analysis_id}, sort=("index", 1))
    out = config.REPORT_DIR / f"phieu_phan_tich_{analysis_id}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                            title="Phiếu phân tích video - dự thảo")
    st = [Paragraph("PHIẾU PHÂN TÍCH VIDEO — DỰ THẢO", H1),
          Paragraph("AI chỉ gợi ý trường hợp cần xem lại; đây không phải kết luận vi phạm hay biên bản xử phạt.", P),
          Spacer(1, 8)]
    summary = [["Video", Paragraph(escape(str(v["original_name"])), P)],
               ["Nguồn", "Camera trực tiếp" if v.get("source") == "live" else "Video tải lên"],
               ["Thời điểm phân tích", _fmt_dt(a.get("finished_at") or a.get("created_at"))],
               ["Mô hình", {"best": "best.pt", "last": "last.pt", "both": "Ensemble YOLO11s + YOLOv8n Cap/Plate", "best_cap": "YOLOv8n Cap/Plate (best_cap_plate.pt)"}.get(a["model"], a["model"])],
               ["Ngưỡng tin cậy", f"{a['conf']:.2f}"],
               ["Số track AI gắn cờ cần xem lại", str(len(vios))]]
    t = Table(summary, colWidths=[5 * cm, 11.4 * cm])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "VN", 9.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke)]))
    st += [t, Spacer(1, 10)]
    if vios:
        rows = [["#", "Track AI", "Biển số OCR", "Khoảng thời gian", "Độ tin cậy"]] + [
            [str(x["index"]), escape(str(x.get("subject_name", f"Track AI #{x['index']}"))),
             escape(str(x.get("plate") or "-")),
             f"{_fmt_time(x.get('first_seen_sec', x['time_sec']))} - {_fmt_time(x.get('last_seen_sec', x['time_sec']))}",
             f"{x['conf']:.0%}"] for x in vios]
        tb = Table(rows, repeatRows=1, colWidths=[1.0 * cm, 4.2 * cm, 4.2 * cm, 4.0 * cm, 2.8 * cm])
        tb.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "VN", 9), ("FONT", (0, 0), (-1, 0), "VN-B", 9),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eefc")),
                                ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey)]))
        st += [Paragraph("Danh sách track AI gắn cờ", H2), tb]
        for x in vios:
            st.append(PageBreak())
            _case_block(x, v["original_name"], st)
    else:
        st.append(Paragraph(
            "AI không gắn cờ trường hợp nào. Điều này không chứng minh video không có vi phạm.",
            P,
        ))
    if a.get("reviewed_at"):
        st += [
            Paragraph("Quyết định xem xét của cán bộ", H2),
            Paragraph(
                f"Trạng thái: {escape(str(a.get('review_status', '-')))}; "
                f"người xem xét: {escape(str(a.get('reviewer') or '-'))}; "
                f"thời điểm: {_fmt_dt(a.get('reviewed_at'))}.",
                P,
            ),
            Paragraph(f"Lý do: {escape(str(a.get('review_reason') or '-'))}", P),
        ]
    doc.build(st, onFirstPage=_footer, onLaterPages=_footer)
    return out


def violation_report(violation_id):
    x = store.get("violations", violation_id)
    a = store.get("analyses", x["analysis_id"])
    v = store.get("videos", a["video_id"])
    out = config.REPORT_DIR / f"phieu_phan_tich_{violation_id}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm)
    st = [Paragraph("PHIẾU PHÂN TÍCH — TRACK AI GẮN CỜ", H1),
          Paragraph("Bản dự thảo để cán bộ xem xét; không phải kết luận vi phạm.", SM),
          Paragraph(f"Ngày lập: {_fmt_dt(time.time())}", SM)]
    _case_block(x, v["original_name"], st)
    if a.get("reviewed_at"):
        st += [
            Paragraph("Quyết định xem xét của cán bộ", H2),
            Paragraph(
                f"Trạng thái: {escape(str(a.get('review_status', '-')))}; "
                f"người xem xét: {escape(str(a.get('reviewer') or '-'))}; "
                f"thời điểm: {_fmt_dt(a.get('reviewed_at'))}.",
                P,
            ),
            Paragraph(f"Lý do: {escape(str(a.get('review_reason') or '-'))}", P),
        ]
    doc.build(st, onFirstPage=_footer, onLaterPages=_footer)
    return out


def citizen_report_pdf(report_id):
    rep = store.get("citizen_reports", report_id)
    if not rep:
        raise ValueError(f"Không tìm thấy tin báo {report_id}")

    ai = rep.get("ai_verification") or {}
    out = config.REPORT_DIR / f"phieu_phan_tich_tinbao_{report_id}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm,
                            title=f"Phiếu xác minh tin báo {report_id}")

    st = [
        Paragraph("PHIẾU PHÂN TÍCH TIN BÁO — DỰ THẢO", H1),
        Paragraph("AI chỉ gợi ý trường hợp cần xem lại; tài liệu này không phải kết luận hay biên bản xử phạt.", SM),
        Spacer(1, 8)
    ]

    # Bảng 1: Thông tin người dân phản ánh
    rep_info = [
        ["Người báo tin", escape(str(rep.get("reporter_name") or "Người dân")),
         "Số điện thoại", escape(str(rep.get("reporter_phone") or "-"))],
        ["Email người báo", escape(str(rep.get("reporter_email") or "-")),
         "Biển số khai báo", escape(str(rep.get("reported_plate") or "(Không cung cấp)"))],
        ["Phương tiện ghi nhận", escape(str(rep.get("reported_vehicle") or "Xe máy")),
         "Thời điểm nộp", _fmt_dt(rep.get("created_at"))],
        ["Tệp video bằng chứng", Paragraph(escape(str(rep.get("original_video_name") or rep.get("video_filename") or "")), P),
         "Mã tin báo", f"#{escape(str(report_id))}"]
    ]
    t1 = Table(rep_info, colWidths=[3.8 * cm, 5.0 * cm, 3.6 * cm, 4.6 * cm])
    t1.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "VN", 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
        ("BACKGROUND", (2, 0), (2, -1), colors.whitesmoke),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))
    st += [Paragraph("1. Thông tin phản ánh từ người dân", H2), t1, Spacer(1, 10)]

    # Bảng 2: Gợi ý phân tích tự động, chờ cán bộ xem xét
    if ai.get("step1_has_violation"):
        if ai.get("is_cap_violation"):
            step1_str = "AI gắn cờ dấu hiệu mũ không đạt chuẩn — cần kiểm tra"
        else:
            step1_str = "AI gắn cờ dấu hiệu không đội mũ — cần kiểm tra"
    else:
        step1_str = "Chưa đủ bằng chứng; không thể kết luận không vi phạm"
    status_vn_map = {
        "MATCHED": "Trùng khớp chính xác sau chuẩn hóa",
        "SIMILAR": "Biển gần giống — cần đối chiếu thủ công",
        "MISMATCHED": "CẢNH BÁO: SAI LỆCH VỚI TIN BÁO",
        "PLATE_NOT_FOUND": "KHÔNG PHÁT HIỆN ĐƯỢC BIỂN SỐ",
        "UNREADABLE": "KHÔNG ĐỌC ĐƯỢC BIỂN SỐ (Bị mờ/che)",
        "AUTO_DETECTED": "AI TỰ ĐỘNG NHẬN DIỆN MỚI"
    }
    p_status_str = status_vn_map.get(ai.get("plate_status"), ai.get("plate_status") or "-")
    plate_review = rep.get("plate_review") or {}
    manual_plate_status_map = {
        "present": "Cán bộ xác nhận có biển số",
        "no_plate": "Cán bộ xác nhận xe không có biển số",
        "unreadable": "Cán bộ xác nhận biển số không đọc được",
    }
    manual_plate_status = manual_plate_status_map.get(
        plate_review.get("status"), "Chưa đối chiếu thủ công"
    )

    ai_info = [
        ["Bước 1: Gợi ý hành vi", escape(step1_str), "Độ tin cậy AI", f"{(ai.get('confidence_no_helmet') or 0):.0%}"],
        ["Bước 2: Biển số AI nhận diện", escape(str(ai.get("plate_detected") or "(Không đọc được)")),
         "Trạng thái đối chiếu", escape(str(p_status_str))],
        ["Đối chiếu biển số thủ công", escape(manual_plate_status), "Biển số xác minh",
         escape(str(plate_review.get("plate") or "-"))],
        ["Mốc AI gợi ý trong clip", _fmt_time(ai.get("violation_time_sec") or 0), "Khung hình số", str(ai.get("frame_index") or "-")],
        ["Phương tiện khai báo", escape(str(ai.get("vehicle_name_confirmed") or rep.get("reported_vehicle") or "xe máy")),
         "Thời điểm phân tích", _fmt_dt(rep.get("finished_at"))],
        ["Trạng thái AI", escape(_ai_status_label(
            rep.get("ai_status") or ai.get("result_status") or rep.get("status")
        )),
         "Trạng thái xem xét", escape(_review_status_label(rep.get("review_status") or "pending"))],
    ]
    t2 = Table(ai_info, colWidths=[4.2 * cm, 4.8 * cm, 3.8 * cm, 4.2 * cm])
    t2.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "VN", 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
        ("BACKGROUND", (2, 0), (2, -1), colors.whitesmoke),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))
    st += [
        Paragraph("2. Gợi ý phân tích tự động (không phải quyết định nghiệp vụ)", H2),
        t2,
        Spacer(1, 4),
        Paragraph("<font color='grey'><i>AI có thể nhận diện nhầm hoặc bỏ sót. Cán bộ cần kiểm tra video gốc, bằng chứng và căn cứ pháp lý hiện hành trước khi đưa ra quyết định.</i></font>", SM),
        Spacer(1, 6)
    ]

    # The PDF remains a draft regardless of the AI result.
    msg = ai.get("confirmation_message") or rep.get("confirmation_message") or ""
    if msg:
        box_data = [[Paragraph(f"<b>GỢI Ý CỦA AI:</b> {escape(msg)}", P)]]
        box_tb = Table(box_data, colWidths=[17.0 * cm])
        box_tb.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef4fc")),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#3366cc")),
            ("PADDING", (0, 0), (-1, -1), 8)
        ]))
        st += [box_tb, Spacer(1, 10)]

    # Bảng 3: Hình ảnh bằng chứng
    ev_rel = ai.get("evidence_image")
    plate_rel = ai.get("plate_crop_image")
    if ev_rel:
        st.append(Paragraph("3. Hình ảnh bằng chứng trích xuất từ clip", H2))
        row = [[_img(ev_rel, 10.5 * cm), _img(plate_rel, 5.5 * cm)]]
        imgs = Table(row, colWidths=[11.2 * cm, 5.8 * cm])
        imgs.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        st.append(imgs)

    if rep.get("reviewed_at"):
        st += [
            Paragraph("3. Quyết định xem xét của cán bộ", H2),
            Paragraph(
                f"Trạng thái: {escape(_review_status_label(rep.get('review_status')))}; "
                f"người duyệt: {escape(str(rep.get('reviewer') or '-'))}; "
                f"thời điểm: {_fmt_dt(rep.get('reviewed_at'))}.",
                P,
            ),
            Paragraph(f"Lý do: {escape(str(rep.get('review_reason') or '-'))}", P),
        ]

    doc.build(st, onFirstPage=_footer, onLaterPages=_footer)
    return out
