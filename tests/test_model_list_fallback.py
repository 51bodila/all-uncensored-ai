import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from uai import models


class ModelListFallbackTests(unittest.TestCase):
    def test_all_missing_cached_models_fall_back_to_bundled_catalog(self):
        with tempfile.TemporaryDirectory() as folder:
            cached = Path(folder) / "cached" / "models.json"
            bundled = Path(folder) / "bundled" / "models.json"
            for path, repo in ((cached, "org/gone"), (bundled, "org/available")):
                path.parent.mkdir()
                path.write_text(json.dumps([{"name": repo, "hf_repo": repo, "quants": {"Q4_K_M": 4}}]))
            cached.with_name("models-status.json").write_text('{"missing": ["org/gone"]}')
            with mock.patch.object(models, "candidate_files", return_value=[cached, bundled]):
                found, source = models.load_models(quiet=True)
            self.assertEqual([m.hf_repo for m in found], ["org/available"])
            self.assertEqual(source, str(bundled))

    def test_inaccessible_candidate_does_not_abort_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "models.json"
            path.write_text('[{"name": "available", "hf_repo": "org/available"}]')
            inaccessible = mock.Mock()
            inaccessible.is_file.side_effect = PermissionError("unreadable parent")
            with mock.patch.object(models, "candidate_files", return_value=[inaccessible, path]):
                found, source = models.load_models(quiet=True)
            self.assertEqual(len(found), 1)
            self.assertEqual(source, str(path))


if __name__ == "__main__":
    unittest.main()
