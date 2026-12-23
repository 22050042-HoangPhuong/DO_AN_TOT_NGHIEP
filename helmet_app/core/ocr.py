"""F03 - Đọc ký tự biển số. Ưu tiên EasyOCR, dự phòng Tesseract (nếu cài).

Biển xe máy Việt Nam thường 2 dòng (59-X1 / 123.45) nên:
  - crop gần vuông -> cắt đôi theo chiều ngang, đọc từng dòng riêng;
  - chuẩn hoá theo vị trí ký tự (2 số đầu là số, ký tự thứ 3 là chữ, phần sau là số)
    để sửa nhầm lẫn O/0, I/1, S/5, B/8...
"""
import re
import threading

import cv2
import numpy as np

_lock = threading.Lock()
_easy = None
_easy_failed = False
_rapid = None


def _get_rapid():
    global _rapid
    if _rapid is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _rapid = RapidOCR()
        except Exception as e:
            print("[ocr] RapidOCR không khả dụng:", e)
    return _rapid


def _rapid_line(gray):
    r = _get_rapid()
    if r is None:
        return None
    try:
        res, _ = r(gray)
        if not res:
            return "", 0.0
        res = sorted(res, key=lambda x: x[0][0][0])
        text = " ".join(i[1] for i in res)
        conf = float(np.mean([float(i[2]) for i in res]))
        return text, conf
    except Exception:
        return None

ALLOW = "ABCDEFGHKLMNPRSTUVXYZ0123456789"  # ký tự hay gặp trên biển số VN
PLATE_CANONICAL_RE = re.compile(r"^\d{2}[A-Z]{1,2}\d?\d{4,5}$")

# nhầm chữ -> số (vị trí phải là số) và số -> chữ (vị trí phải là chữ)
L2D = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "T": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
D2L = {"0": "D", "1": "L", "2": "Z", "5": "S", "6": "G", "8": "B", "4": "A"}

SER = "[A-HK-NP-VX-Z]"   # chữ series hợp lệ (VN không dùng I, J, O, Q, W)
HEAD_RE = re.compile(rf"^\d{{2}}{SER}{{1,2}}\d?$")
SINGLE_RE5 = re.compile(rf"^(\d{{2}})({SER}{{1,2}}\d?)(\d{{5}})$")
SINGLE_RE4 = re.compile(rf"^(\d{{2}})({SER}{{1,2}}\d?)(\d{{4}})$")


def _get_easy():
    global _easy, _easy_failed
    if _easy is None and not _easy_failed:
        try:
            import easyocr
            import torch
            _easy = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
        except Exception as e:  # noqa  (không tải được model, thiếu mạng...)
            print("[ocr] EasyOCR không dùng được:", e)
            _easy_failed = True
    return _easy


def _variants(crop):
    """Ảnh xám phóng to (>=120px cao): bản CLAHE và bản gốc."""
    h = crop.shape[0]
    scale = max(1.0, 120 / max(h, 1))
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return [cv2.createCLAHE(2.0, (8, 8)).apply(g), g]


def _easy_line(gray):
    """Đọc 1 dòng chữ. Trả về (text, conf) hoặc None nếu EasyOCR không có."""
    r = _get_easy()
    if r is None:
        return None
    with _lock:
        res = r.readtext(gray, allowlist=ALLOW + "-.", detail=1, paragraph=False)
    if not res:
        return "", 0.0
    res = sorted(res, key=lambda x: x[0][0][0])           # trái -> phải
    return " ".join(i[1] for i in res), float(np.mean([i[2] for i in res]))


def _tess_line(gray):
    try:
        import pytesseract
    except Exception:
        return None
    best = ("", 0.0)
    for img in (gray, cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]):
        try:
            d = pytesseract.image_to_data(
                img, config=f"--psm 7 -c tessedit_char_whitelist={ALLOW}-.",
                output_type=pytesseract.Output.DICT)
        except Exception:
            return None
        words = [(w, float(c)) for w, c in zip(d["text"], d["conf"]) if w.strip() and float(c) >= 0]
        if words:
            conf = float(np.mean([c for _, c in words])) / 100
            if conf > best[1]:
                best = (" ".join(w for w, _ in words), conf)
    return best


def _read_line(gray):
    out = _rapid_line(gray)
    if out and out[0].strip():
        return out
    out = _easy_line(gray)
    return out if out is not None else (_tess_line(gray) or ("", 0.0))


def _alnum(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def _fmt_tail(d):
    return f"{d[:3]}.{d[3:]}" if len(d) == 5 else d


def normalize_two_lines(l1, l2):
    """Biển 2 dòng: dòng 1 = '59X1', dòng 2 = '12345'. Trả về (text, hợp lệ, là một phần?)"""
    a, b = _alnum(l1), _alnum(l2)
    if len(a) >= 3:
        a = "".join(L2D.get(c, c) if i < 2 else (D2L.get(c, c) if i == 2 else c) for i, c in enumerate(a))
    b = "".join(L2D.get(c, c) for c in b)
    heads = [a] + ([a[:3] + L2D[a[3]]] if len(a) == 4 and a[3] in L2D else [])
    for h in heads:
        if HEAD_RE.match(h) and re.fullmatch(r"\d{4,5}", b):
            return f"{h[:2]}-{h[2:]} {_fmt_tail(b)}", True, False

    # Đọc được dòng 1 (phần đầu biển: ví dụ 59-X1)
    for h in heads:
        if HEAD_RE.match(h):
            if b:
                return f"{h[:2]}-{h[2:]} {b}... (1 phần)", False, True
            return f"{h[:2]}-{h[2:]}... (1 phần)", False, True

    # Đọc được dòng 2 (phần đuôi biển: ví dụ 123.45)
    if re.fullmatch(r"\d{4,5}", b):
        if a:
            return f"{a} {_fmt_tail(b)} (1 phần)", False, True
        return f"... {_fmt_tail(b)} (1 phần)", False, True

    raw = f"{a} {b}".strip()
    if len(raw) >= 3:
        return f"{raw} (1 phần)", False, True
    return raw, False, False


def normalize_single_line(s):
    """Biển 1 dòng (ô tô / biển dài): '30A12345' -> '30-A 123.45'."""
    raw = _alnum(s)
    if len(raw) < 4:
        return raw, False, False
    s_norm = "".join(L2D.get(c, c) if (i < 2 or i >= 4) else (D2L.get(c, c) if i == 2 else c) for i, c in enumerate(raw))
    for rx in (SINGLE_RE5, SINGLE_RE4):
        m = rx.match(s_norm)
        if m:
            return f"{m[1]}-{m[2]} {_fmt_tail(m[3])}", True, False
    return f"{raw} (1 phần)", False, True


def clean(text):
    t = re.sub(r"[^A-Z0-9.\- ]", "", (text or "").upper())
    return re.sub(r"\s+", " ", t).strip(" .-")


def clean_plate_raw(p):
    return re.sub(r"[^A-Z0-9]", "", (p or "").upper())


def compare_plates(reported, detected):
    """
    So sánh biển số người dân báo với biển số AI nhận diện được.
    Trả về: (status, details)
    status thuộc: 'MATCHED', 'MISMATCHED', 'UNREADABLE', 'AUTO_DETECTED'
    """
    r_raw = clean_plate_raw(reported)
    d_raw = clean_plate_raw(detected)

    if not d_raw or not PLATE_CANONICAL_RE.fullmatch(d_raw):
        return "UNREADABLE", (
            "OCR chưa đọc được đầy đủ biển số theo định dạng dự kiến; "
            "cán bộ cần kiểm tra ảnh crop"
        )

    if not r_raw:
        return "AUTO_DETECTED", f"Người dân không cung cấp biển số. AI nhận diện: {detected}"

    if r_raw == d_raw:
        return "MATCHED", f"Biển số nhận diện [{detected}] trùng khớp chính xác sau chuẩn hóa với thông tin phản ánh [{reported}]"

    import difflib
    ratio = difflib.SequenceMatcher(None, r_raw, d_raw).ratio()
    if not PLATE_CANONICAL_RE.fullmatch(r_raw) or ratio >= 0.5:
        return "SIMILAR", (
            f"Biển số nhận diện [{detected}] gần giống ({ratio*100:.0f}%) "
            f"với thông tin phản ánh [{reported}]; cần cán bộ đối chiếu thủ công"
        )

    return "MISMATCHED", f"Biển số sai lệch: Người dân báo [{reported}], nhưng biển số nhận diện thực tế trên xe là [{detected}]"


def read_plate(crop):
    """Trả về (text, confidence 0..1). text rỗng nếu không đọc được."""
    if crop is None or crop.size == 0:
        return "", 0.0
    h, w = crop.shape[:2]
    two_lines = w / max(h, 1) < 2.2
    best = ("", 0.0, False, False)
    for gray in _variants(crop):
        if two_lines:
            mid, ov = gray.shape[0] // 2, max(2, gray.shape[0] // 25)
            (t1, c1), (t2, c2) = _read_line(gray[:mid + ov]), _read_line(gray[mid - ov:])
            text, valid, partial = normalize_two_lines(t1, t2)
            conf = (c1 + c2) / 2 if (t1 and t2) else (c1 if t1 else c2)
        else:
            t, conf = _read_line(gray)
            text, valid, partial = normalize_single_line(t)
            if not valid and not partial:
                text = clean(t)
                partial = len(clean_plate_raw(text)) >= 3
        if valid:
            conf = min(1.0, conf + 0.15)      # thưởng nếu đúng định dạng biển số VN
        elif partial:
            conf = min(0.85, max(0.20, conf)) # ghi nhận biển số đọc được 1 phần
        if text and (valid, conf) > (best[2], best[1]):
            best = (text, conf, valid, partial)
        if valid and conf > 0.6:
            break                             # đã đủ tốt, khỏi thử biến thể khác
    return best[0], best[1]


def vote(crops):
    """Đọc nhiều ảnh crop của cùng một xe; gộp phiếu theo chuỗi, chọn chuỗi có tổng điểm cao nhất."""
    score, conf = {}, {}
    for c in crops:
        t, s = read_plate(c)
        if not t:
            continue
        valid = bool(re.search(r"\d{2}-[A-Z]{1,2}\d? \d{3}(\.\d{2}|\d)", t)) and ("(1 phần)" not in t)
        is_partial = "(1 phần)" in t
        score[t] = score.get(t, 0) + s + (1.0 if valid else (0.25 if is_partial else 0.0))
        conf[t] = max(conf.get(t, 0), s)
    if not score:
        return "", 0.0
    t = max(score, key=score.get)
    return t, conf[t]
