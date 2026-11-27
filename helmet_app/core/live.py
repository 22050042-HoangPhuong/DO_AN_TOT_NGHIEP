"""F10 - Phân tích luồng webcam / camera IP (RTSP, HTTP) trực tiếp."""
import threading
import time

import cv2

import config
from core.pipeline import Analyzer, draw
from core.store import store, new_id, now


class LiveSession:
    def __init__(self):
        self.thread = None
        self.running = False
        self.frame_jpg = None
        self.analyzer = None
        self.analysis_id = None
        self.error = None
        self.lock = threading.Lock()
        self._stop = threading.Event()   # yêu cầu dừng; `running` chỉ tắt sau khi đã chốt kết quả

    def status(self):
        return {"running": self.running, "analysis_id": self.analysis_id, "error": self.error,
                "violations": self.analyzer.count if self.analyzer else 0}

    def start(self, source, mode, conf, stride):
        if self.running:
            raise RuntimeError("Camera đang chạy")
        src = int(source) if str(source).strip().isdigit() else str(source).strip()
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được nguồn camera: {source}")
        vid = store.insert("videos", {"original_name": f"Camera trực tiếp ({source})", "filename": None,
                                      "source": "live", "created_at": now()})
        a = store.insert("analyses", {"video_id": vid["_id"], "model": mode, "conf": conf, "stride": stride,
                                      "status": "processing", "progress": 0, "violations": 0, "created_at": now(),
                                      "source": "live"})
        self.analysis_id, self.error, self.frame_jpg = a["_id"], None, None
        self.analyzer = Analyzer(self.analysis_id, mode, conf)
        self._stop.clear()
        self.running = True
        self.thread = threading.Thread(target=self._loop, args=(cap, stride), daemon=True)
        self.thread.start()

    def _loop(self, cap, stride):
        t0, idx = time.time(), 0
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "Mất tín hiệu camera"
                    break
                if idx % max(1, stride) == 0:
                    self.analyzer.process(frame, time.time() - t0, idx)
                    store.update("analyses", self.analysis_id, {"violations": self.analyzer.count})
                small = draw(frame, self.analyzer.last_dets)
                if small.shape[1] > 960:
                    r = 960 / small.shape[1]
                    small = cv2.resize(small, None, fx=r, fy=r)
                ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                with self.lock:
                    self.frame_jpg = buf.tobytes()
                idx += 1
        except Exception as e:  # noqa
            self.error = str(e)
        finally:
            cap.release()
            try:
                n = self.analyzer.finish()      # chốt các track còn lại (có OCR) trước khi báo đã dừng
                store.update("analyses", self.analysis_id, {"status": "done", "progress": 100,
                                                            "violations": n, "finished_at": now(), "note": self.error})
                from core import notify
                notify.add_notification("done", f"Phiên camera trực tiếp kết thúc: {n} trường hợp nghi ngờ.", self.analysis_id)
            except Exception as e:  # noqa
                self.error = str(e)
            finally:
                self.running = False

    def stop(self):
        self._stop.set()

    def mjpeg(self):
        """Phát MJPEG; tự kết thúc khi phiên dừng để trình duyệt/luồng không bị treo."""
        last = None
        while True:
            with self.lock:
                jpg = self.frame_jpg
            if jpg is not None and jpg is not last:
                last = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            elif not self.running:
                return
            time.sleep(0.04)


live = LiveSession()
