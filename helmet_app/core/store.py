"""F07 - Lưu toàn bộ metadata ứng dụng vào tệp JSON cục bộ."""
import json
import threading
import time
import uuid

import config


def new_id():
    return uuid.uuid4().hex[:12]


def now():
    return time.time()


class JsonStore:
    kind = "Tệp JSON cục bộ (data/db.json)"

    def __init__(self):
        self.path = config.DATA_DIR / "db.json"
        self.lock = threading.RLock()
        self.data = {}
        self._last_mtime = 0
        if self.path.exists():
            self._reload_if_needed()
        else:
            self._save()

    def _reload_if_needed(self):
        if not self.path.exists():
            return
        mtime = self.path.stat().st_mtime_ns
        if mtime == self._last_mtime:
            return
        loaded = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Database file must contain a JSON object: {self.path}")
        self.data = loaded
        self._last_mtime = mtime

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
        self._last_mtime = self.path.stat().st_mtime_ns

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


store = JsonStore()
