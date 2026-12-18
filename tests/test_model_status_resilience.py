import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from uai import models, state, update


class StatusResilienceTests(unittest.TestCase):
    def test_malformed_status_shape_does_not_break_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "models.json"
            status = path.with_name("models-status.json")
            blocked = models._BROKEN_TEMPLATES.copy()
            self.assertEqual(models.missing_repos(path), blocked)
            for data in ([], None, 4, "unavailable", {"missing": 3}, {"missing": "org/model"}):
                with self.subTest(data=data):
                    status.write_text(json.dumps(data))
                    self.assertEqual(models.missing_repos(path), blocked)
            status.write_text(json.dumps({"missing": ["ORG/Model", None, 3]}), encoding="utf-8-sig")
            self.assertEqual(models.missing_repos(path), blocked | {"org/model"})

    def test_invalid_download_keeps_previous_status(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            path = Path(folder) / "models-status.json"
            original = b'{"missing": ["org/old"]}'
            for data in (b'[]', b'null', b'{"missing": 3}', b'{"missing": [null]}'):
                with self.subTest(data=data):
                    path.write_bytes(original)
                    self.assertIsNone(update.save_status(lambda url: data))
                    self.assertEqual(path.read_bytes(), original)

    def test_status_write_error_is_optional_and_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            path = Path(folder) / "models-status.json"
            original = b'{"missing": []}'
            path.write_bytes(original)
            with mock.patch.object(update.os, "replace", side_effect=OSError("disk full")):
                self.assertIsNone(update.save_status(lambda url: b'{"missing": ["org/new"]}'))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["models-status.json"])


if __name__ == "__main__":
    unittest.main()
