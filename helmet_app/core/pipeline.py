"""Lõi phân tích: phát hiện -> ghép biển số với người không đội mũ -> theo dõi -> OCR -> lưu bằng chứng.
Dùng chung cho video tải lên (F01/F02) và camera trực tiếp (F10)."""
import math
import shutil
import subprocess
from pathlib import Path

import cv2

import config
from core import detector, ocr, reid, traffic_signal
from core.store import store, new_id, now

COLORS = {
    config.CLS_HELMET: (80, 200, 80),          # Xanh lá: có mũ đạt chuẩn
    config.CLS_NO_HELMET: (50, 50, 240),       # Đỏ: không mũ (vi phạm)
    config.CLS_PLATE: (240, 160, 30),          # Cam: biển số
    config.CLS_INVALID_HELMET: (0, 140, 255)   # Cam/Đỏ: mũ lưỡi trai, mũ vải vi phạm
}


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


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


class Track:
    def __init__(self, tid, box, t_sec=0.0, frame_idx=0):
        self.id, self.box = tid, box
        self.start_t = t_sec
        self.end_t = t_sec
        self.start_frame = frame_idx
        self.end_frame = frame_idx
        self.frame_indices = {frame_idx}
        self.first_center = _center(box)
        self.last_center = _center(box)
        self.hits, self.missed = 1, 0
        self.best_score = -1.0
        self.best = None            # dict bằng chứng tốt nhất
        self.plate_crops = []       # [(conf, crop)] tối đa 5
        self.snapshots = []         # [{'img': bytes, 't': t_sec, 'frame': frame_idx, 'conf': conf}]
        self.is_cap = False
        self.saved = False
        self.feature = None
        self.crop = None

    def add_plate_crop(self, conf, crop):
        self.plate_crops.append((conf, crop))
        self.plate_crops.sort(key=lambda x: -x[0])
        del self.plate_crops[5:]


def _jpg(img, q=88):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


def draw(frame, dets):
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        c = COLORS.get(d["cls"], (255, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        label_text = d["name"]
        if d.get("cls") == config.CLS_INVALID_HELMET:
            label_text = "Non luoi trai (Vi pham)"
        elif d.get("cls") == config.CLS_NO_HELMET:
            label_text = "Khong doi non (Vi pham)"
        elif d.get("cls") == config.CLS_HELMET:
            label_text = "Mu BH dat chuan"
        elif d.get("cls") == config.CLS_PLATE:
            label_text = "Bien so"
        label = f'{label_text} {d["conf"]:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), c, -1)
        cv2.putText(out, label, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class Analyzer:
    """Xử lý từng khung hình, giữ trạng thái theo dõi và gom cụm đối tượng vi phạm vào CSDL."""

    def __init__(self, analysis_id, mode, conf, min_hits=config.MIN_HITS, max_age=15,
                 record_results=True):
        self.aid, self.mode, self.conf = analysis_id, mode, conf
        self.min_hits, self.max_age = min_hits, max_age
        self.record_results = record_results
        self.tracks, self.next_id = [], 1
        self.finished_tracks = []
        self.ev_dir = config.EVIDENCE_DIR / analysis_id
        if self.record_results:
            self.ev_dir.mkdir(parents=True, exist_ok=True)
        self.count = 0
        self.last_dets = []

    # ---- xử lý 1 khung ----
    def process(self, frame, t_sec, frame_idx, detections=None, verified_heads=None):
        # Lấy box ở ngưỡng thấp để duy trì track, sau đó áp dụng ngưỡng đã chọn.
        track_conf = min(0.35, self.conf)
        dets = detector.detect(frame, self.mode, track_conf) if detections is None else list(detections)
        if self.conf > track_conf:
            dets = [d for d in dets if d["conf"] >= self.conf]

        # Phần 1: Quét đối tượng nghi vấn vi phạm (đầu trần hoặc nón lưỡi trai/vải)
        raw_heads = [d for d in dets if d["cls"] in (config.CLS_NO_HELMET, config.CLS_INVALID_HELMET)]
        plates = [d for d in dets if d["cls"] == config.CLS_PLATE]

        # Phần 2: Thẩm định xem người đó CÓ ĐANG NGỒI TRÊN XE MÁY hay không
        # Logic ghép 3 mảnh ghép (Đầu - Người - Xe máy) loại trừ triệt để người đi bộ
        heads = list(verified_heads) if verified_heads is not None else []
        if verified_heads is None and raw_heads:
            from core import rider_detector
            vehicle_boxes, person_boxes, moto_boxes = rider_detector.detect_traffic_objects(
                frame, conf=0.15, return_motos=True
            )
            plate_boxes = [p["box"] for p in plates]
            for h in raw_heads:
                is_rider, reason = rider_detector.is_violation(
                    h["box"], person_boxes, moto_boxes, plate_boxes=plate_boxes
                )
                if is_rider:
                    heads.append(h)
                # Người đi bộ / đứng ven đường không ngồi xe máy -> Bỏ qua, không tính là vi phạm!

        # Danh sách đối tượng hiển thị/vẽ bằng chứng:
        # Giữ nguyên Mũ BH đạt chuẩn (xanh), Biển số (cam) và CHỈ vẽ vi phạm (đỏ) trên NGƯỜI ĐI XE MÁY!
        # Tuyệt đối không vẽ khung vi phạm lên người đi bộ / đứng đường!
        helmets_and_plates = [d for d in dets if d["cls"] in (config.CLS_HELMET, config.CLS_PLATE)]
        valid_dets = helmets_and_plates + heads
        self.last_dets = valid_dets

        unmatched = list(self.tracks)
        for h in sorted(heads, key=lambda d: -d["conf"]):
            tr, best_iou = None, 0.0
            (bx1, by1, bx2, by2) = h["box"]
            (bx_c, by_c) = (bx1 + bx2) / 2, (by1 + by2) / 2
            bw, bh = max(bx2 - bx1, 1), max(by2 - by1, 1)

            hx1, hy1, hx2, hy2 = map(int, h["box"])
            hh, hw = max(1, hy2 - hy1), max(1, hx2 - hx1)
            # Trích xuất crop người vi phạm (đầu + thân trên) để so sánh ngoại hình (Re-ID)
            crop_violator = frame[max(0, hy1 - 10):min(frame.shape[0], hy2 + int(hh * 1.6)),
                                  max(0, hx1 - int(hw * 0.3)):min(frame.shape[1], hx2 + int(hw * 0.3))]
            feat = reid.extract_feature(crop_violator) if (crop_violator is not None and crop_violator.size > 0) else None

            # 1. Tìm track có IOU cao nhất (bám sát liên tục)
            for cand in unmatched:
                iou = _iou(cand.box, h["box"])
                if iou > 0.15 and iou > best_iou:
                    tr, best_iou = cand, iou

            # 2. Nếu IOU thấp do xe di chuyển nhanh trong 1-3 khung hình: so sánh khoảng cách tâm VÀ ngoại hình Re-ID
            if tr is None and unmatched:
                best_dist = 1e9
                for cand in unmatched:
                    if cand.missed <= 3:
                        (cx, cy) = cand.last_center
                        dist = math.hypot(bx_c - cx, by_c - cy)
                        if dist <= 1.2 * max(bw, bh) and dist < best_dist:
                            if cand.feature is not None and feat is not None:
                                sim = reid.compute_similarity(cand.feature, feat)
                                if sim < 0.68:
                                    continue  # Ngoại hình khác biệt rõ rệt -> Không phải cùng 1 người!
                            tr, best_dist = cand, dist

            if tr is None:
                # Chỉ khởi tạo track mới nếu độ tin cậy đạt mức tin cậy khởi điểm (>= 0.55 hoặc >= self.conf)
                if h["conf"] >= min(0.55, self.conf):
                    tr = Track(self.next_id, h["box"], t_sec, frame_idx)
                    self.next_id += 1
                    self.tracks.append(tr)
            else:
                unmatched.remove(tr)
                tr.hits += 1
                tr.frame_indices.add(frame_idx)
            
            if tr is not None:
                tr.box, tr.missed = h["box"], 0
                tr.last_center = (bx_c, by_c)
                tr.end_t = t_sec
                tr.end_frame = frame_idx
                if h.get("is_cap") or h["cls"] == config.CLS_INVALID_HELMET:
                    tr.is_cap = True
                if self.record_results and crop_violator is not None and crop_violator.size > 0:
                    tr.crop = crop_violator.copy()

                plate = match_plate(h["box"], plates) if self.record_results else None
                score = h["conf"] + (0.5 + 0.3 * plate["conf"] if plate else 0)
                if self.record_results and plate:
                    x1, y1, x2, y2 = map(int, plate["box"])
                    pad = 4
                    crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
                    if crop.size:
                        tr.add_plate_crop(plate["conf"], crop.copy())

                if self.record_results:
                    annotated_jpg = _jpg(draw(frame, valid_dets))
                    crop_jpg = _jpg(crop_violator) if (crop_violator is not None and crop_violator.size > 0) else None

                    # Lưu ảnh bằng chứng vào track định kỳ (cách nhau >= 1.2s)
                    if not tr.snapshots or (t_sec - tr.snapshots[-1]["t"] >= 1.2):
                        tr.snapshots.append({
                            "img": annotated_jpg, "crop_img": crop_jpg, "t": t_sec, "frame": frame_idx,
                            "conf": h["conf"], "is_cap": (h["cls"] == config.CLS_INVALID_HELMET)
                        })

                if score > tr.best_score:
                    tr.best_score = score
                    if feat is not None:
                        tr.feature = feat
                    if self.record_results:
                        tr.best = {"img": annotated_jpg, "crop_img": crop_jpg, "t": t_sec, "frame": frame_idx,
                                   "conf": h["conf"], "plate_box": plate["box"] if plate else None,
                                   "plate_img": _jpg(tr.plate_crops[0][1]) if plate and tr.plate_crops else None}
                    else:
                        tr.best = {"conf": h["conf"]}

        for tr in unmatched:
            tr.missed += 1
        self._flush(final=False)
        return dets

    def _flush(self, final):
        keep = []
        for tr in self.tracks:
            if final or tr.missed > self.max_age:
                # Chỉ lưu hồ sơ khi đối tượng xuất hiện tối thiểu min_hits lần và đạt ngưỡng tin cậy của người dùng
                can_keep = (tr.hits >= self.min_hits) and (tr.best is not None) and (tr.best["conf"] >= self.conf or tr.best_score >= self.conf)
                if can_keep:
                    self.finished_tracks.append(tr)
            else:
                keep.append(tr)
        self.tracks = keep

    def finish(self):
        self._flush(final=True)
        return self._cluster_and_save_subjects()

    # ---- Gom cụm các đoạn track thành từng ĐỐI TƯỢNG VI PHẠM DUY NHẤT (F04, F05) ----
    def _cluster_and_save_subjects(self):
        # Fallback linh động: Đảm bảo không bỏ sót bất kỳ track nào có bằng chứng
        if not self.finished_tracks:
            for tr in self.tracks:
                if tr.hits >= self.min_hits and tr.best:
                    self.finished_tracks.append(tr)
        if not self.finished_tracks:
            return 0

        # Sắp xếp các đoạn track theo thời gian bắt đầu
        tracks = sorted(self.finished_tracks, key=lambda tr: tr.start_t)
        subjects = []

        for tr in tracks:
            merged = False
            for sub in subjects:
                # 1. Kiểm tra xuất hiện đồng thời: Hai track cùng xuất hiện trong 1 frame -> 100% là 2 người khác nhau!
                overlap_frames = sub["frame_indices"] & tr.frame_indices
                if overlap_frames:
                    continue  # Xuất hiện đồng thời ở 2 tọa độ khác nhau -> là 2 người khác nhau!

                # 2. Kiểm tra khoảng cách thời gian, vị trí không gian và đặc trưng nhận diện ngoại hình (Re-ID)
                gap = tr.start_t - sub["last_seen_sec"]
                sim = reid.compute_similarity(sub.get("feature"), tr.feature)
                dx = tr.first_center[0] - sub["last_center"][0]
                dy = abs(tr.first_center[1] - sub["last_center"][1])
                dist = math.hypot(dx, dy)

                # Phân định người vi phạm chuẩn xác bằng trí tuệ nhân tạo:
                # 1. So khớp ngoại hình Re-ID cao qua các góc quay khác nhau (cùng 1 người xuất hiện lại):
                is_high_reid = (sim >= 0.76) and (0 <= gap <= 8.0) and (sub["is_cap"] == tr.is_cap)
                # 2. Cùng quỹ đạo di chuyển trên làn đường qua gián đoạn ngắn (dy nhỏ, gap <= 1.2s, ngoại hình khớp):
                is_trajectory = (0 <= gap <= 1.2) and (dy < 80.0) and (dist < 500.0) and (sim >= 0.65 or sub.get("feature") is None or tr.feature is None) and (sub["is_cap"] == tr.is_cap)
                # 3. Xe di chuyển liên tục cự ly gần (dist < 180px, gap <= 1.5s):
                is_continuous = (0 <= gap <= 1.5) and (dist < 180.0) and (sim >= 0.65 or sub.get("feature") is None or tr.feature is None)
                # 4. Rung giật khung hình nhẹ (gap < 0, dist < 80px):
                is_jitter = (gap < 0) and (dist < 80.0)

                can_merge = is_high_reid or is_trajectory or is_continuous or is_jitter
                if can_merge:
                    sub["tracks"].append(tr)
                    sub["frame_indices"].update(tr.frame_indices)
                    sub["first_seen_sec"] = min(sub["first_seen_sec"], tr.start_t)
                    sub["last_seen_sec"] = max(sub["last_seen_sec"], tr.end_t)
                    sub["last_center"] = tr.last_center
                    sub["first_frame"] = min(sub["first_frame"], tr.start_frame)
                    sub["last_frame"] = max(sub["last_frame"], tr.end_frame)
                    sub["total_hits"] += tr.hits
                    sub["is_cap"] = sub["is_cap"] or tr.is_cap
                    sub["plate_crops"].extend(tr.plate_crops)
                    sub["snapshots"].extend(tr.snapshots)
                    if tr.feature is not None and (sub.get("feature") is None or tr.best_score > sub["best_score"]):
                        sub["feature"] = tr.feature
                    if tr.best_score > sub["best_score"]:
                        sub["best_score"] = tr.best_score
                        sub["best"] = tr.best
                    merged = True
                    break
            if not merged:
                subjects.append({
                    "index": len(subjects) + 1,
                    "frame_indices": set(tr.frame_indices),
                    "first_seen_sec": tr.start_t,
                    "last_seen_sec": tr.end_t,
                    "first_frame": tr.start_frame,
                    "last_frame": tr.end_frame,
                    "first_center": tr.first_center,
                    "last_center": tr.last_center,
                    "total_hits": tr.hits,
                    "is_cap": tr.is_cap,
                    "best_score": tr.best_score,
                    "best": tr.best,
                    "feature": tr.feature,
                    "plate_crops": list(tr.plate_crops),
                    "snapshots": list(tr.snapshots),
                    "tracks": [tr]
                })

        # Ghi nhận từng Đối tượng vi phạm vào CSDL và lưu hình ảnh bằng chứng
        self.count = len(subjects)
        if not self.record_results:
            return self.count

        for sub in subjects:
            sub_idx = sub["index"]
            vid = new_id()
            is_cap = sub["is_cap"]
            v_title = "Không đội nón bảo hiểm (NĐ 100 & 123)"
            v_detail = "Phát hiện đội mũ lưỡi trai / nón vải không đạt chuẩn" if is_cap else "Phát hiện đầu trần không đội mũ bảo hiểm"

            # Nhận diện biển số (bỏ phiếu từ tất cả các lần crop của đối tượng này)
            plate_text, plate_conf = "", 0.0
            if sub["plate_crops"]:
                sub["plate_crops"].sort(key=lambda x: -x[0])
                crops_to_vote = [c for _, c in sub["plate_crops"][:5]]
                plate_text, plate_conf = ocr.vote(crops_to_vote)

            # Lưu ảnh crop biển số (nếu có)
            plate_img_rel = None
            if sub["best"].get("plate_img"):
                p_path = self.ev_dir / f"sub_{sub_idx}_plate.jpg"
                p_path.write_bytes(sub["best"]["plate_img"])
                plate_img_rel = f"evidence/{self.aid}/sub_{sub_idx}_plate.jpg"

            # Lưu ảnh cận cảnh người vi phạm (Zoom-in Crop)
            crop_img_rel = None
            if sub["best"].get("crop_img"):
                c_path = self.ev_dir / f"sub_{sub_idx}_crop.jpg"
                c_path.write_bytes(sub["best"]["crop_img"])
                crop_img_rel = f"evidence/{self.aid}/sub_{sub_idx}_crop.jpg"

            # Lưu ảnh chụp rõ nhất (Best overall image)
            best_img_rel = f"evidence/{self.aid}/sub_{sub_idx}_best.jpg"
            (self.ev_dir / f"sub_{sub_idx}_best.jpg").write_bytes(sub["best"]["img"])

            # Tuyển chọn 4 - 6 ảnh bằng chứng ở các góc quay / thời điểm khác nhau của người này
            all_snaps = sub["snapshots"]
            # Bổ sung ảnh best nếu chưa có
            if not any(abs(s["t"] - sub["best"]["t"]) < 0.5 for s in all_snaps):
                all_snaps.append(sub["best"])
            all_snaps.sort(key=lambda s: s["t"])

            # Lấy 5 - 6 ảnh phân bổ đều dọc theo hành trình di chuyển
            if len(all_snaps) > 6:
                step = (len(all_snaps) - 1) / 5.0
                chosen = [all_snaps[int(round(i * step))] for i in range(6)]
            else:
                chosen = all_snaps

            saved_snaps = []
            for s_idx, snap in enumerate(chosen):
                snap_name = f"sub_{sub_idx}_snap_{s_idx + 1}.jpg"
                (self.ev_dir / snap_name).write_bytes(snap["img"])
                t_val = snap["t"]
                # Gán nhãn ngữ cảnh dễ nhận biết
                if s_idx == 0:
                    lbl = "Thời điểm bắt đầu phát hiện"
                elif s_idx == len(chosen) - 1:
                    lbl = "Khoảnh khắc rời góc quan sát"
                elif abs(t_val - sub["best"]["t"]) < 1.0:
                    lbl = "Khoảnh khắc rõ nét nhất"
                elif is_cap and (s_idx == len(chosen) // 2):
                    lbl = "Khoảnh khắc góc nhìn rõ nón lưỡi trai / nón vải"
                else:
                    lbl = f"Khoảnh khắc di chuyển ({t_val:.1f}s)"

                saved_snaps.append({
                    "image": f"evidence/{self.aid}/{snap_name}",
                    "time_sec": round(t_val, 2),
                    "frame": snap["frame"],
                    "conf": round(snap["conf"], 2),
                    "label": lbl
                })

            store.insert("violations", {
                "_id": vid,
                "analysis_id": self.aid,
                "index": sub_idx,
                "subject_name": f"Đối tượng vi phạm #{sub_idx}",
                "violation_type": v_title,
                "violation_detail": v_detail,
                "is_cap_violation": is_cap,
                "first_seen_sec": round(sub["first_seen_sec"], 2),
                "last_seen_sec": round(sub["last_seen_sec"], 2),
                "duration_sec": round(sub["last_seen_sec"] - sub["first_seen_sec"], 1),
                "total_hits": sub["total_hits"],
                "plate": plate_text,
                "plate_conf": round(plate_conf, 3),
                "plate_edited": False,
                "conf": round(sub["best"]["conf"], 3),
                "time_sec": round(sub["best"]["t"], 2),
                "frame": sub["best"]["frame"],
                "image": best_img_rel,
                "crop_image": crop_img_rel or best_img_rel,
                "plate_image": plate_img_rel,
                "snapshots": saved_snaps,
                "detected_at": now(),
            })

        return self.count


def _get_ffmpeg():
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _reencode_h264(src, dst):
    """Trình duyệt không phát được mp4v của OpenCV -> chuyển sang H.264 nếu có ffmpeg."""
    exe = _get_ffmpeg()
    if not exe:
        return False
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)])
    return r.returncode == 0


def _carry_forward_traffic_reviews(events, previous_analyses, event_field,
                                   current_analysis_id, time_tolerance=0.5):
    result = [dict(event) for event in events]
    reviewed = {}
    for analysis in previous_analyses:
        if (
            analysis.get("_id") == current_analysis_id
            or analysis.get("analysis_type") != "red_light"
            or analysis.get("status") != "done"
        ):
            continue
        for event in analysis.get(event_field) or []:
            history = event.get("review_history") or []
            decision = event.get("review_status")
            if not history or decision not in ("confirmed", "dismissed"):
                continue
            if history[-1].get("decision") != decision:
                continue
            origin = (
                event.get("carried_forward_from_analysis_id") or analysis["_id"],
                event.get("carried_forward_event_index", event.get("index")),
            )
            reviewed.setdefault(origin, (analysis["_id"], event, decision))

    candidates = []
    for reviewed_index, (_, event, _) in enumerate(reviewed.values()):
        event_time = event.get("time_sec")
        if event_time is None:
            continue
        for current_index, current in enumerate(result):
            if (
                current.get("vehicle_type") != event.get("vehicle_type")
                or current.get("violation_type") != event.get("violation_type")
                or current.get("time_sec") is None
            ):
                continue
            difference = abs(float(current["time_sec"]) - float(event_time))
            if difference <= time_tolerance:
                candidates.append((difference, reviewed_index, current_index))

    matched_reviews = set()
    matched_events = set()
    review_items = list(reviewed.values())
    for _, reviewed_index, current_index in sorted(candidates):
        if reviewed_index in matched_reviews or current_index in matched_events:
            continue
        analysis_id, previous_event, decision = review_items[reviewed_index]
        review_history = list(previous_event.get("review_history") or [])
        latest_review = review_history[-1]
        result[current_index].update({
            "review_status": decision,
            "reviewer": previous_event.get("reviewer") or latest_review.get("reviewer"),
            "reviewed_at": previous_event.get("reviewed_at") or latest_review.get("reviewed_at"),
            "review_history": review_history,
            "carried_forward_from_analysis_id": (
                previous_event.get("carried_forward_from_analysis_id")
                or analysis_id
            ),
            "carried_forward_event_index": previous_event.get(
                "carried_forward_event_index",
                previous_event.get("index"),
            ),
        })
        matched_reviews.add(reviewed_index)
        matched_events.add(current_index)

    for reviewed_index, (analysis_id, previous_event, decision) in enumerate(review_items):
        if reviewed_index in matched_reviews or decision != "confirmed":
            continue
        copied = dict(previous_event)
        copied["index"] = len(result) + 1
        copied["carried_forward_from_analysis_id"] = (
            previous_event.get("carried_forward_from_analysis_id") or analysis_id
        )
        copied["carried_forward_event_index"] = previous_event.get(
            "carried_forward_event_index",
            previous_event.get("index"),
        )
        result.append(copied)
    return result


def analyze_video(analysis_id):
    """Chạy trong luồng nền. Cập nhật tiến độ vào CSDL."""
    a = store.get("analyses", analysis_id)
    video = store.get("videos", a["video_id"])
    path = config.VIDEO_DIR / video["filename"]
    try:
        store.update("analyses", analysis_id, {"status": "processing", "progress": 0, "started_at": now()})
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError("Không mở được video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw = config.ANNOTATED_DIR / f"{analysis_id}_raw.mp4"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        # Xoá các vi phạm cũ của analysis này để cập nhật dữ liệu mới chính xác
        for v in store.find("violations", {"analysis_id": analysis_id}):
            store.delete("violations", {"_id": v["_id"]})

        traffic_only = a.get("analysis_type") == "red_light"
        traffic_analyzer = None
        an = None
        if traffic_only:
            traffic_analyzer = traffic_signal.TrafficSignalAnalyzer(
                analysis_id, a["traffic_config"],
                confidence=a.get("conf", config.TRAFFIC_DEFAULT_CONFIDENCE),
                motorcycle_confidence=a.get(
                    "motorcycle_conf",
                    config.TRAFFIC_DEFAULT_MOTORCYCLE_CONFIDENCE,
                ),
                image_size=a.get("imgsz", config.TRAFFIC_IMAGE_SIZE),
            )
        else:
            an = Analyzer(
                analysis_id,
                a.get("model", config.DETECT_MODE),
                a.get("conf", config.HELMET_DEFAULT_CONF),
            )
        default_stride = (
            config.TRAFFIC_DEFAULT_STRIDE
            if traffic_only else config.HELMET_DEFAULT_STRIDE
        )
        stride = max(1, int(a.get("stride", default_stride)))
        idx, counts = 0, {"helmet": 0, "no_helmet": 0, "plate": 0}
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                if traffic_analyzer:
                    traffic_analyzer.process(frame, idx, idx / fps)
                if an:
                    dets = an.process(frame, idx / fps, idx)
                    for d in dets:
                        counts[d["name"]] = counts.get(d["name"], 0) + 1
                if idx % (stride * 10) == 0:
                    store.update("analyses", analysis_id, {"progress": round(idx / total * 100, 1),
                                                           "violations": an.count if an else 0,
                                                           "traffic_violations": len(traffic_analyzer.events)
                                                           if traffic_analyzer else 0,
                                                           "lane_violations": len(traffic_analyzer.lane_events)
                                                           if traffic_analyzer else 0})
            annotated = traffic_analyzer.annotate(frame) if traffic_analyzer else frame
            if an:
                annotated = draw(annotated, an.last_dets)
            writer.write(annotated)
            idx += 1
        cap.release()
        writer.release()
        n = an.finish() if an else 0

        traffic_events = traffic_analyzer.events if traffic_analyzer else []
        lane_events = traffic_analyzer.lane_events if traffic_analyzer else []
        if traffic_analyzer:
            previous_analyses = store.find(
                "analyses", {"video_id": a["video_id"]},
                sort=("created_at", -1),
            )
            traffic_events = _carry_forward_traffic_reviews(
                traffic_events, previous_analyses, "traffic_events", analysis_id,
            )
            lane_events = _carry_forward_traffic_reviews(
                lane_events, previous_analyses, "lane_events", analysis_id,
            )
        all_traffic_events = traffic_events + lane_events
        confirmed_count = sum(
            event.get("review_status") == "confirmed"
            for event in all_traffic_events
        )
        dismissed_count = sum(
            event.get("review_status") == "dismissed"
            for event in all_traffic_events
        )

        out_name = None
        final = config.ANNOTATED_DIR / f"{analysis_id}.mp4"
        if _reencode_h264(raw, final):
            raw.unlink(missing_ok=True)
            out_name = f"annotated/{analysis_id}.mp4"
        store.update("analyses", analysis_id, {
            "status": "done", "progress": 100, "violations": n, "frames": idx, "fps": fps,
            "detections": counts, "traffic_violations": len(traffic_events)
            if traffic_analyzer else 0,
            "traffic_confirmed_violations": confirmed_count,
            "traffic_dismissed_events": dismissed_count,
            "traffic_pending_reviews": len(all_traffic_events) - confirmed_count - dismissed_count,
            "traffic_events": traffic_events,
            "lane_violations": len(lane_events)
            if traffic_analyzer else 0,
            "lane_events": lane_events,
            "annotated_video": out_name, "finished_at": now()})
        from core import notify
        if not traffic_only:
            notify.on_analysis_done(analysis_id)
    except Exception as e:  # noqa
        store.update("analyses", analysis_id, {"status": "error", "error": str(e), "finished_at": now()})
        from core import notify
        notify.add_notification("error", f"Phân tích video '{video['original_name']}' thất bại: {e}", analysis_id)
