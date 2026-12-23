"""core/citizen_pipeline.py
Quy trình thẩm định 2 bước tự động cho tin báo phản ánh từ người dân:
  Bước 1: Quét video phát hiện hành vi không đội nón bảo hiểm (no_helmet).
  Bước 2: Nếu có vi phạm -> Khoanh vùng biển số (plate) liên kết với người vi phạm (match_plate).
  Bước 3: Nhận dạng ký tự OCR biển số & Phân loại 3+1 trạng thái đối chiếu:
          - MATCHED: Đúng biển số người dân đã báo.
          - MISMATCHED: Sai lệch so với tin báo (Báo biển X nhưng thực tế là xe Y).
          - PLATE_NOT_FOUND / UNREADABLE: Không phát hiện hoặc không đọc được biển số.
          - AUTO_DETECTED: Người dân không báo biển, AI tự động quét và cập nhật.
  Bước 4: Tổng hợp xác nhận đối tượng (Anh B), phương tiện (xe Wave) và lập hồ sơ chứng cứ.
"""
import math
import shutil
import subprocess
from pathlib import Path
import cv2

import config
from core import detector, ocr
from core.pipeline import Analyzer
from core.store import store, now

COLORS = {
    config.CLS_HELMET: (80, 200, 80),          # Xanh lá: có mũ đạt chuẩn
    config.CLS_NO_HELMET: (50, 50, 240),       # Đỏ: không mũ (vi phạm)
    config.CLS_PLATE: (240, 160, 30),          # Cam: biển số
    config.CLS_INVALID_HELMET: (0, 140, 255)   # Cam/Đỏ: mũ lưỡi trai, mũ vải vi phạm
}


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def match_plate(head, plates):
    """Biển số của xe máy nằm bên dưới đầu người lái và gần như cùng trục dọc."""
    hw, hh = head[2] - head[0], head[3] - head[1]
    hcx, hcy = _center(head)
    best, best_d = None, 1e9
    for p in plates:
        pcx, pcy = _center(p["box"])
        dy, dx = pcy - hcy, abs(pcx - hcx)
        if dy < 0.5 * hh or dy > 10 * hh or dx > 3 * max(hw, hh * 0.8):
            continue
        d = math.hypot(dx, dy)
        if d < best_d:
            best, best_d = p, d
    return best


def draw_annotations(frame, dets):
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        c = COLORS.get(d["cls"], (255, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        label = f"{d['name']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), c, -1)
        cv2.putText(out, label, (x1 + 2, max(th, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _get_ffmpeg():
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _reencode_h264(src, dst):
    exe = _get_ffmpeg()
    if not exe:
        return False
    r = subprocess.run([
        exe, "-y", "-loglevel", "error", "-i", str(src),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)
    ])
    return r.returncode == 0


def _update_analysis(report, fields):
    analysis_id = report.get("analysis_id")
    if analysis_id:
        store.update("analyses", analysis_id, fields)


def verify_citizen_report(report_id):
    """
    Tiến trình phân tích video và đối chiếu tin báo phản ánh.
    Chạy trong Background ThreadPool.
    """
    report = store.get("citizen_reports", report_id)
    if not report:
        return

    video_path = config.VIDEO_DIR / report["video_filename"]
    ev_dir = config.EVIDENCE_DIR / "reports" / report_id
    ev_dir.mkdir(parents=True, exist_ok=True)

    try:
        started_at = now()
        store.update("citizen_reports", report_id, {
            "status": "processing",
            "progress": 5,
            "started_at": started_at
        })
        _update_analysis(report, {
            "status": "processing", "progress": 5, "started_at": started_at,
        })

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError("Không thể mở tệp video đầu vào.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = total_frames / fps

        raw_annotated = config.ANNOTATED_DIR / f"rep_{report_id}_raw.mp4"
        writer = cv2.VideoWriter(str(raw_annotated), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        model_key = report.get("model", "best")
        conf_thresh = float(report.get("conf", config.HELMET_DEFAULT_CONF))
        stride = max(1, int(report.get("stride", config.HELMET_DEFAULT_STRIDE)))
        person_tracker = Analyzer(
            report.get("analysis_id") or f"citizen-{report_id}",
            model_key,
            conf_thresh,
            record_results=False,
        )

        frame_idx = 0
        no_helmet_frame_hits = 0
        best_evidence = None
        best_evidence_score = -1.0
        plate_crops = []
        found_any_plate = False
        top_snapshots = []

        # Quét từng khung hình của video
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            current_dets = []
            if frame_idx % stride == 0:
                t_sec = frame_idx / fps
                current_dets = detector.detect(frame, mode=model_key, conf=conf_thresh)
                
                # Quét hành vi vi phạm: Không đội mũ (đầu trần) HOẶC Đội mũ không đạt chuẩn (mũ lưỡi trai, mũ vải)
                raw_heads_no_helmet = [d for d in current_dets if d["cls"] in (config.CLS_NO_HELMET, config.CLS_INVALID_HELMET)]
                plates = [d for d in current_dets if d["cls"] == config.CLS_PLATE]

                # Bước kiểm định phương tiện: Logic 3 mảnh ghép loại trừ triệt để người đi bộ / qua đường
                heads_no_helmet = []
                if raw_heads_no_helmet:
                    from core import rider_detector
                    v_boxes, p_boxes, m_boxes = rider_detector.detect_traffic_objects(frame, conf=0.15, return_motos=True)
                    plate_boxes = [p["box"] for p in plates]
                    for h in raw_heads_no_helmet:
                        is_r, _ = rider_detector.is_violation(h["box"], p_boxes, m_boxes, plate_boxes=plate_boxes)
                        if is_r:
                            heads_no_helmet.append(h)

                # Lọc danh sách vẽ video: CHỈ vẽ Mũ đạt chuẩn, Biển số và Người vi phạm đang đi xe
                # Tuyệt đối không vẽ khung vi phạm lên người đi bộ
                helmets_and_plates = [d for d in current_dets if d["cls"] in (config.CLS_HELMET, config.CLS_PLATE)]
                current_dets = helmets_and_plates + heads_no_helmet
                person_tracker.process(
                    frame,
                    t_sec,
                    frame_idx,
                    detections=current_dets,
                    verified_heads=heads_no_helmet,
                )

                if heads_no_helmet:
                    no_helmet_frame_hits += 1
                    # Sắp xếp lấy đầu người vi phạm có độ tin cậy cao nhất
                    best_head = max(heads_no_helmet, key=lambda x: x["conf"])
                    
                    # Bước 2: Tìm biển số xe tương ứng
                    plate = match_plate(best_head["box"], plates)
                    
                    # Chụp trích xuất các khung hình vi phạm phân bổ trên toàn bộ video (cách nhau tối thiểu 1.5s)
                    if not top_snapshots or (frame_idx - top_snapshots[-1]["frame_idx"] >= fps * 1.5):
                        snap_path = ev_dir / f"snap_{frame_idx}.jpg"
                        cv2.imwrite(str(snap_path), draw_annotations(frame, [best_head] + ([plate] if plate else [])))
                        top_snapshots.append({
                            "image": f"evidence/reports/{report_id}/snap_{frame_idx}.jpg",
                            "frame_idx": frame_idx,
                            "t_sec": round(t_sec, 2),
                            "conf": round(best_head["conf"], 2),
                            "is_cap": (best_head["cls"] == config.CLS_INVALID_HELMET),
                            "violation_name": "Đội mũ lưỡi trai / nón vải vi phạm" if (best_head["cls"] == config.CLS_INVALID_HELMET) else "Không đội mũ bảo hiểm (đầu trần)"
                        })
                    
                    score = best_head["conf"]
                    plate_crop_img = None
                    if plate:
                        found_any_plate = True
                        score += 0.5 + 0.3 * plate["conf"]
                        px1, py1, px2, py2 = map(int, plate["box"])
                        pad = 4
                        crop = frame[max(0, py1 - pad):py2 + pad, max(0, px1 - pad):px2 + pad]
                        if crop.size:
                            plate_crops.append((plate["conf"], crop.copy()))
                            plate_crop_img = crop.copy()

                    if score > best_evidence_score:
                        best_evidence_score = score
                        ev_dets = [best_head] + ([plate] if plate else [])
                        is_cap_violation = (best_head["cls"] == config.CLS_INVALID_HELMET)
                        best_evidence = {
                            "frame_img": draw_annotations(frame, ev_dets),
                            "t_sec": t_sec,
                            "frame_idx": frame_idx,
                            "conf": best_head["conf"],
                            "has_plate": bool(plate),
                            "plate_conf": plate["conf"] if plate else 0.0,
                            "plate_crop": plate_crop_img,
                            "is_cap_violation": is_cap_violation,
                            "head_cls": best_head["cls"],
                            "head_name": best_head["name"]
                        }

                if frame_idx % (stride * 10) == 0:
                    prog = min(90, round((frame_idx / total_frames) * 90, 1))
                    store.update("citizen_reports", report_id, {"progress": prog})
                    _update_analysis(report, {"progress": prog})

            writer.write(draw_annotations(frame, current_dets))
            frame_idx += 1

        cap.release()
        writer.release()
        detected_person_count = person_tracker.finish()

        # Chuyển đổi video annotated sang H.264
        annotated_video_rel = None
        final_annotated = config.ANNOTATED_DIR / f"rep_{report_id}.mp4"
        if _reencode_h264(raw_annotated, final_annotated):
            raw_annotated.unlink(missing_ok=True)
            annotated_video_rel = f"annotated/rep_{report_id}.mp4"

        # ==========================================
        # ĐÁNH GIÁ KẾT QUẢ THEO 2 BƯỚC THẨM ĐỊNH
        # ==========================================
        suspect_name = report.get("suspect_name") or "Đối tượng vi phạm"
        reported_vehicle = report.get("reported_vehicle") or "xe máy"
        reported_plate = report.get("reported_plate", "").strip()

        # BƯỚC 1: Kiểm tra hành vi không đội nón bảo hiểm
        has_no_helmet_violation = detected_person_count > 0 and best_evidence is not None

        if not has_no_helmet_violation:
            # A detector miss is not evidence that riders complied with helmet rules.
            confirmation_message = (
                f"AI chưa ghi nhận đủ bằng chứng về hành vi cần xem xét trong video "
                f"({duration_sec:.1f} giây). Kết quả này không xác nhận người đi xe "
                "đã đội mũ đúng quy định; cần cán bộ xem lại video gốc."
            )
            finished_at = now()
            ai_result = {
                "result_status": "inconclusive",
                "step1_has_violation": False,
                "confidence_no_helmet": 0.0,
                "detected_person_count": 0,
                "no_helmet_hits": no_helmet_frame_hits,
                "no_helmet_frame_hits": no_helmet_frame_hits,
                "step2_plate_detected": False,
                "plate_status": "NONE",
                "plate_detected": "",
                "plate_details": "Không phát hiện hành vi vi phạm nên không quét biển số.",
                "confirmation_message": confirmation_message,
                "annotated_video": annotated_video_rel,
                "duration_sec": round(duration_sec, 2),
                "total_frames": frame_idx
            }
            store.update("citizen_reports", report_id, {
                "status": "done",
                "ai_status": "inconclusive",
                "review_status": "pending",
                "progress": 100,
                "ai_verification": ai_result,
                "finished_at": finished_at
            })
            _update_analysis(report, {
                "status": "done",
                "progress": 100,
                "violations": 0,
                "review_status": "pending",
                "citizen_result": confirmation_message,
                "annotated_video": annotated_video_rel,
                "frames": frame_idx,
                "fps": fps,
                "finished_at": finished_at,
            })
            from core import notify
            notify.on_citizen_report_done(report_id)
            return

        # BƯỚC 2 & 3: Có hành vi không đội nón -> Xử lý biển số & OCR
        evidence_img_path = ev_dir / "evidence.jpg"
        cv2.imwrite(str(evidence_img_path), best_evidence["frame_img"])
        evidence_img_rel = f"evidence/reports/{report_id}/evidence.jpg"

        plate_crop_rel = None
        detected_plate_text = ""
        plate_conf = 0.0

        if best_evidence["plate_crop"] is not None:
            plate_img_path = ev_dir / "plate_crop.jpg"
            cv2.imwrite(str(plate_img_path), best_evidence["plate_crop"])
            plate_crop_rel = f"evidence/reports/{report_id}/plate_crop.jpg"

        if plate_crops:
            # Sắp xếp và lấy các crop có độ tin cậy tốt nhất
            plate_crops.sort(key=lambda x: -x[0])
            crops_to_vote = [c for _, c in plate_crops[:4]]
            detected_plate_text, plate_conf = ocr.vote(crops_to_vote)

        # Đánh giá 3 trạng thái của Biển số
        if not found_any_plate:
            plate_status = "PLATE_NOT_FOUND"
            plate_details = "Không phát hiện được vùng biển số trên xe (do góc quay camera phía trước hoặc bị che khuất)."
        elif not detected_plate_text:
            plate_status = "UNREADABLE"
            plate_details = "Phát hiện được vùng biển số xe nhưng ảnh bị mờ, rung lắc hoặc che khuất; OCR không đọc được ký tự."
        else:
            # Có đọc được biển số -> đối chiếu với biển số người dân báo
            plate_status, plate_details = ocr.compare_plates(reported_plate, detected_plate_text)

        # Describe an AI candidate only; an officer makes the case decision.
        time_mmss = f"{int(best_evidence['t_sec'] // 60):02d}:{best_evidence['t_sec'] % 60:04.1f}"
        
        status_label_map = {
            "MATCHED": f"Biển kiểm soát: {detected_plate_text} (TRÙNG KHỚP với thông tin phản ánh)",
            "MISMATCHED": f"Biển kiểm soát nhận diện thực tế: {detected_plate_text} (CẢNH BÁO SAI LỆCH với tin báo [{reported_plate}])",
            "PLATE_NOT_FOUND": "Biển kiểm soát: KHÔNG PHÁT HIỆN ĐƯỢC (Góc quay không thấy biển số)",
            "UNREADABLE": "Biển kiểm soát: KHÔNG ĐỌC ĐƯỢC KÝ TỰ (Ảnh biển số bị mờ/che khuất)",
            "AUTO_DETECTED": f"Biển kiểm soát AI tự động nhận diện: {detected_plate_text} (Người dân không cung cấp trước)"
        }
        plate_summary_line = status_label_map.get(plate_status, f"Biển số: {detected_plate_text}")

        is_cap = best_evidence.get("is_cap_violation", False)
        if is_cap:
            violation_title = "Đội mũ lưỡi trai / mũ vải không đúng quy chuẩn kỹ thuật (Nghị định 168/2024/NĐ-CP & Luật số 36/2024/QH15)"
            violation_desc = "ĐỘI MŨ LƯỠI TRAI/MŨ VẢI KHÔNG ĐẠT CHUẨN QCVN 2:2021/BKHCN"
            violation_legal = "Nghị định 168/2024/NĐ-CP (Đ7 K2 Điểm h) & Luật số 36/2024/QH15 (Đ10 K2) - Phạt 400.000 - 600.000 VNĐ"
        else:
            violation_title = "Không đội mũ bảo hiểm cho người đi mô tô, xe máy (Đầu trần)"
            violation_desc = "KHÔNG ĐỘI MŨ BẢO HIỂM KHI ĐIỀU KHIỂN PHƯƠNG TIỆN"
            violation_legal = "Nghị định 168/2024/NĐ-CP (Đ7 K2 Điểm h) & Luật số 36/2024/QH15 (Đ10 K2) - Phạt 400.000 - 600.000 VNĐ"

        confirmation_message = (
            f"AI ghi nhận dấu hiệu {violation_desc.lower()} ở {detected_person_count} "
            f"người trên {reported_vehicle}. Đề xuất cán bộ xem lại trường hợp "
            f"tại {time_mmss} (giây thứ {best_evidence['t_sec']:.1f}) trong clip. "
            f"{plate_summary_line}. Đây chưa phải kết luận vi phạm. "
            f"Thông tin người gửi khai báo: {suspect_name}."
        )

        if len(top_snapshots) > 12:
            step = (len(top_snapshots) - 1) / 11
            top_snapshots = [top_snapshots[int(round(i * step))] for i in range(12)]

        finished_at = now()
        ai_result = {
            "result_status": "needs_review",
            "step1_has_violation": True,
            "violation_type": violation_title,
            "is_cap_violation": is_cap,
            "violation_legal_basis": violation_legal,
            "confidence_no_helmet": round(best_evidence["conf"], 3),
            "detected_person_count": detected_person_count,
            "no_helmet_hits": no_helmet_frame_hits,
            "no_helmet_frame_hits": no_helmet_frame_hits,
            "violation_time_sec": round(best_evidence["t_sec"], 2),
            "frame_index": best_evidence["frame_idx"],
            "step2_plate_detected": found_any_plate,
            "plate_status": plate_status,
            "plate_reported": reported_plate,
            "plate_detected": detected_plate_text,
            "plate_confidence": round(plate_conf, 3),
            "plate_details": plate_details,
            "vehicle_name_confirmed": reported_vehicle,
            "evidence_image": evidence_img_rel,
            "plate_crop_image": plate_crop_rel,
            "snapshots": top_snapshots,
            "confirmation_message": confirmation_message,
            "annotated_video": annotated_video_rel,
            "duration_sec": round(duration_sec, 2),
            "total_frames": frame_idx
        }
        store.update("citizen_reports", report_id, {
            "status": "done",
            "ai_status": "needs_review",
            "review_status": "pending",
            "progress": 100,
            "ai_verification": ai_result,
            "finished_at": finished_at
        })
        _update_analysis(report, {
            "status": "done",
            "progress": 100,
            "violations": detected_person_count,
            "review_status": "pending",
            "citizen_result": confirmation_message,
            "annotated_video": annotated_video_rel,
            "frames": frame_idx,
            "fps": fps,
            "finished_at": finished_at,
        })
        from core import notify
        notify.on_citizen_report_done(report_id)

    except Exception as e:
        finished_at = now()
        store.update("citizen_reports", report_id, {
            "status": "error",
            "error": str(e),
            "finished_at": finished_at
        })
        _update_analysis(report, {
            "status": "error",
            "error": str(e),
            "finished_at": finished_at,
        })
