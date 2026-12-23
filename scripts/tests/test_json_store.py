import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "helmet_app"))

import config  # noqa: E402
from core.store import JsonStore  # noqa: E402


class JsonStoreTests(unittest.TestCase):
    def test_database_is_created_and_data_survives_reopening(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(config, "DATA_DIR", Path(temp_dir)):
                first = JsonStore()
                self.assertTrue(first.path.is_file())
                self.assertEqual(json.loads(first.path.read_text(encoding="utf-8")), {})

                saved = first.insert("videos", {
                    "source_id": "fixed-camera",
                    "traffic_config": {"direction_boundary": [[0.4, 0.0], [0.4, 1.0]]},
                })
                reopened = JsonStore()
                self.assertEqual(reopened.get("videos", saved["_id"]), saved)

                reopened.update("videos", saved["_id"], {"title": "Updated"})
                third_open = JsonStore()
                self.assertEqual(
                    third_open.get("videos", saved["_id"])["title"], "Updated"
                )

    def test_invalid_json_is_reported_without_replacing_the_database(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "db.json"
            database_path.write_text("{", encoding="utf-8")
            with patch.object(config, "DATA_DIR", Path(temp_dir)):
                with self.assertRaises(json.JSONDecodeError):
                    JsonStore()
            self.assertEqual(database_path.read_text(encoding="utf-8"), "{")


if __name__ == "__main__":
    unittest.main()
