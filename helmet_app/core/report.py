"""F08 - Xuất biên bản PDF (hỗ trợ tiếng Việt bằng font DejaVu)."""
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


def _img(rel, width):
    p = config.DATA_DIR / rel if rel else None
    if p and p.exists():
        from PIL import Image as PI
        w, h = PI.open(p).size
        return Image(str(p), width=width, height=width * h / w)
    return Paragraph("(không có ảnh)", SM)


def _case_block(v, video_name, st):
    st.append(Paragraph(f"Đối tượng vi phạm #{v['index']} - {v['violation_type']}", H2))
    seen_str = f"{_fmt_time(v.get('first_seen_sec', v['time_sec']))} - {_fmt_time(v.get('last_seen_sec', v['time_sec']))}" if v.get("first_seen_sec") else _fmt_time(v["time_sec"])
    dur_str = f"{v.get('duration_sec', 0)}s ({v.get('total_hits', v.get('hits', 1))} frames)"
    info = [
        ["Biển số nhận diện", v.get("plate") or "Không đọc được", "Độ tin cậy AI", f"{v['conf']:.0%}"],
        ["Khoảng thời gian trong video", seen_str, "Thời lượng xuất hiện", dur_str],
        ["Video nguồn", Paragraph(video_name, P), "Thời điểm rõ nhất", _fmt_time(v["time_sec"])],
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
    out = config.REPORT_DIR / f"bienban_{analysis_id}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                            title="Biên bản ghi nhận trường hợp nghi ngờ vi phạm")
    st = [Paragraph("BIÊN BẢN GHI NHẬN TRƯỜNG HỢP NGHI NGỜ VI PHẠM", H1),
          Paragraph("Người điều khiển xe máy không đội mũ bảo hiểm", P), Spacer(1, 8)]
    summary = [["Video", Paragraph(v["original_name"], P)],
               ["Nguồn", "Camera trực tiếp" if v.get("source") == "live" else "Video tải lên"],
               ["Thời điểm phân tích", _fmt_dt(a.get("finished_at") or a.get("created_at"))],
               ["Mô hình", {"best": "best.pt", "last": "last.pt", "both": "best.pt + last.pt (gộp)"}.get(a["model"], a["model"])],
               ["Ngưỡng tin cậy", f"{a['conf']:.2f}"],
               ["Số đối tượng vi phạm phát hiện", str(len(vios))]]
    t = Table(summary, colWidths=[5 * cm, 11.4 * cm])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "VN", 9.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke)]))
    st += [t, Spacer(1, 10)]
    if vios:
        rows = [["#", "Đối tượng", "Biển số", "Khoảng thời gian", "Độ tin cậy"]] + [
            [str(x["index"]), x.get("subject_name", f"Đối tượng #{x['index']}"), x.get("plate") or "-", f"{_fmt_time(x.get('first_seen_sec', x['time_sec']))} - {_fmt_time(x.get('last_seen_sec', x['time_sec']))}", f"{x['conf']:.0%}"] for x in vios]
        tb = Table(rows, repeatRows=1, colWidths=[1.0 * cm, 4.2 * cm, 4.2 * cm, 4.0 * cm, 2.8 * cm])
        tb.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "VN", 9), ("FONT", (0, 0), (-1, 0), "VN-B", 9),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eefc")),
                                ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey)]))
        st += [Paragraph("Danh sách trường hợp", H2), tb]
        for x in vios:
            st.append(PageBreak())
            _case_block(x, v["original_name"], st)
    else:
        st.append(Paragraph("Không ghi nhận trường hợp nghi ngờ nào.", P))
    doc.build(st, onFirstPage=_footer, onLaterPages=_footer)
    return out


def violation_report(violation_id):
    x = store.get("violations", violation_id)
    a = store.get("analyses", x["analysis_id"])
    v = store.get("videos", a["video_id"])
    out = config.REPORT_DIR / f"bienban_{violation_id}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm)
    st = [Paragraph("BIÊN BẢN GHI NHẬN TRƯỜNG HỢP NGHI NGỜ VI PHẠM", H1),
          Paragraph(f"Ngày lập: {_fmt_dt(time.time())}", SM)]
    _case_block(x, v["original_name"], st)
    doc.build(st, onFirstPage=_footer, onLaterPages=_footer)
    return out


def citizen_report_pdf(report_id):
    rep = store.get("citizen_reports", report_id)
    if not rep:
        raise ValueError(f"Không tìm thấy tin báo {report_id}")

    ai = rep.get("ai_verification") or {}
    out = config.REPORT_DIR / f"xacminh_tinbao_{report_id}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm,
                            title=f"Phiếu xác minh tin báo {report_id}")

    st = [
        Paragraph("PHIẾU XÁC MINH TIN BÁO PHẢN ÁNH VI PHẠM GIAO THÔNG", H1),
        Paragraph("Hệ thống Trí tuệ Nhân tạo & Thị giác Máy tính tự động thẩm định video ngắn", SM),
        Spacer(1, 8)
    ]

    # Bảng 1: Thông tin người dân phản ánh
    rep_info = [
        ["Người báo tin", rep.get("reporter_name") or "Người dân", "Số điện thoại", rep.get("reporter_phone") or "-"],
        ["Email người báo", rep.get("reporter_email") or "-", "Biển số khai báo", rep.get("reported_plate") or "(Không cung cấp)"],
        ["Phương tiện ghi nhận", rep.get("reported_vehicle") or "Xe máy", "Thời điểm nộp", _fmt_dt(rep.get("created_at"))],
        ["Tệp video bằng chứng", Paragraph(rep.get("original_video_name") or rep.get("video_filename") or "", P), "Mã tin báo", f"#{report_id}"]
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

    # Bảng 2: Kết quả thẩm định AI
    if ai.get("step1_has_violation"):
        if ai.get("is_cap_violation"):
            step1_str = "CÓ VI PHẠM (Đội nón lưỡi trai/nón vải không đạt chuẩn)"
        else:
            step1_str = "CÓ VI PHẠM (Không đội nón bảo hiểm - đầu trần)"
    else:
        step1_str = "KHÔNG PHÁT HIỆN VI PHẠM"
    status_vn_map = {
        "MATCHED": "ĐÚNG BIỂN SỐ ĐÃ BÁO (Trùng khớp)",
        "MISMATCHED": "CẢNH BÁO: SAI LỆCH VỚI TIN BÁO",
        "PLATE_NOT_FOUND": "KHÔNG PHÁT HIỆN ĐƯỢC BIỂN SỐ",
        "UNREADABLE": "KHÔNG ĐỌC ĐƯỢC BIỂN SỐ (Bị mờ/che)",
        "AUTO_DETECTED": "AI TỰ ĐỘNG NHẬN DIỆN MỚI"
    }
    p_status_str = status_vn_map.get(ai.get("plate_status"), ai.get("plate_status") or "-")

    ai_info = [
        ["Bước 1: Hành vi mũ bảo hiểm", step1_str, "Độ tin cậy AI", f"{(ai.get('confidence_no_helmet') or 0):.0%}"],
        ["Bước 2: Biển số AI nhận diện", ai.get("plate_detected") or "(Không đọc được)", "Trạng thái đối chiếu", p_status_str],
        ["Thời điểm vi phạm trong clip", _fmt_time(ai.get("violation_time_sec") or 0), "Khung hình số", str(ai.get("frame_index") or "-")],
        ["Phương tiện xác nhận", ai.get("vehicle_name_confirmed") or rep.get("reported_vehicle") or "xe Wave", "Thời điểm thẩm định", _fmt_dt(rep.get("finished_at"))]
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
        Paragraph("2. Kết quả phân tích đối chiếu bằng AI", H2),
        t2,
        Spacer(1, 4),
        Paragraph("<font color='grey'><i>* Căn cứ pháp lý: Khoản 2 Điều 10 Luật Trật tự, an toàn giao thông đường bộ 2024 (Luật số 36/2024/QH15) kết hợp Điểm h, i Khoản 2 Điều 7 Nghị định 168/2024/NĐ-CP (có hiệu lực từ 01/01/2025, thay thế NĐ 100/2019 và NĐ 123/2021) và QCVN 2:2021/BKHCN: Phạt tiền từ 400.000 đến 600.000 VNĐ đối với hành vi không đội MBH hoặc đội mũ không đạt chuẩn (mũ lưỡi trai, nón vải, nón thời trang...). Điều 33 Luật số 36/2024/QH15 quy định tiếp nhận dữ liệu kỹ thuật số từ nhân dân phục vụ xử phạt nguội.</i></font>", SM),
        Spacer(1, 6)
    ]

    # Ghi chú kết luận chính thức
    msg = ai.get("confirmation_message") or rep.get("confirmation_message") or ""
    if msg:
        box_data = [[Paragraph(f"<b>KẾT LUẬN XÁC NHẬN:</b> {msg}", P)]]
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

    doc.build(st, onFirstPage=_footer, onLaterPages=_footer)
    return out
