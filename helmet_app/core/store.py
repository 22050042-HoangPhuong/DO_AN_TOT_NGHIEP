"""F07 - Lưu trữ dữ liệu bằng MongoDB. Nếu không kết nối được MongoDB thì dùng file JSON dự phòng
(cùng giao diện) để ứng dụng vẫn chạy được khi demo."""
import json
import threading
import time
import uuid

import config


def new_id():
    return uuid.uuid4().hex[:12]


def now():
    return time.time()


class MongoStore:
    kind = "MongoDB NoSQL (Trung tâm Smart City)"

    def __init__(self):
        from pymongo import MongoClient
        self.client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=2000)
        self.client.admin.command("ping")
        self.db = self.client[config.MONGO_DB]
        self.db.violations.create_index("analysis_id")
        self.db.analyses.create_index("created_at")
        self.db.citizen_reports.create_index("created_at")

    def insert(self, coll, doc):
        doc = dict(doc)
        doc.setdefault("_id", new_id())
        self.db[coll].insert_one(doc)
        return doc

    def get(self, coll, _id):
        return self.db[coll].find_one({"_id": _id})

    def update(self, coll, _id, fields):
        self.db[coll].update_one({"_id": _id}, {"$set": fields})

    def find(self, coll, flt=None, sort=None, limit=0):
        cur = self.db[coll].find(flt or {})
        if sort:
            cur = cur.sort(sort[0], sort[1])
        if limit:
            cur = cur.limit(limit)
        return list(cur)

    def delete(self, coll, flt):
        self.db[coll].delete_many(flt)


class JsonStore:
    kind = "Local JSON Engine (Lưu trữ Biên / Ngoại tuyến)"

    def __init__(self):
        self.path = config.DATA_DIR / "db.json"
        self.lock = threading.RLock()
        self.data = {}
        self._last_mtime = 0
        self._reload_if_needed()

    def _reload_if_needed(self):
        if self.path.exists():
            try:
                mtime = self.path.stat().st_mtime
                if mtime != self._last_mtime:
                    self._last_mtime = mtime
                    self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
        try:
            self._last_mtime = self.path.stat().st_mtime
        except Exception:
            pass

    def insert(self, coll, doc):
        doc = dict(doc)
        doc.setdefault("_id", new_id())
        with self.lock:
            self._reload_if_needed()
            self.data.setdefault(coll, {})[doc["_id"]] = doc
            self._save()
        return doc

    def get(self, coll, _id):
        with self.lock:
            self._reload_if_needed()
            d = self.data.get(coll, {}).get(_id)
            return json.loads(json.dumps(d)) if d else None

    def update(self, coll, _id, fields):
        with self.lock:
            self._reload_if_needed()
            if _id in self.data.get(coll, {}):
                self.data[coll][_id].update(fields)
                self._save()

    def find(self, coll, flt=None, sort=None, limit=0):
        with self.lock:
            self._reload_if_needed()
            rows = [json.loads(json.dumps(r)) for r in self.data.get(coll, {}).values()
                    if all(r.get(k) == v for k, v in (flt or {}).items())]
        if sort:
            rows.sort(key=lambda r: r.get(sort[0], 0), reverse=sort[1] == -1)
        return rows[:limit] if limit else rows

    def delete(self, coll, flt):
        with self.lock:
            self._reload_if_needed()
            rows = self.data.get(coll, {})
            for k in [k for k, r in rows.items() if all(r.get(a) == b for a, b in flt.items())]:
                del rows[k]
            self._save()


def _make():
    try:
        return MongoStore()
    except Exception as e:  # noqa
        print(f"[store] Không kết nối được MongoDB ({e.__class__.__name__}), dùng JSON dự phòng.")
        return JsonStore()


store = _make()
