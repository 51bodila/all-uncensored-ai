import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from uai import models, state, update


class CatalogBomTests(unittest.TestCase):
    def test_normalization_accepts_bom_text_and_bytes(self):
        text = "\ufeff" + json.dumps([{"name": "New Model", "hf_repo": "org/new", "quants": {"Q4_K_M": 2}}])
        for value in (text, text.encode("utf-8"), bytearray(text.encode("utf-8"))):
            with self.subTest(type=type(value).__name__):
                self.assertEqual(models.normalize(value)[0].hf_repo, "org/new")

    def test_catalog_accepted_and_saved_by_update_is_loaded_on_next_command(self):
        data = b'\xef\xbb\xbf[{"name":"New Model","hf_repo":"org/new","quants":{"Q4_K_M":2}}]'
        self.assertEqual(len(update.validate(data)), 1)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            path = update.save(data)
            with mock.patch.object(models, "candidate_files", return_value=[path]):
                found, source = models.load_models(quiet=True)
            self.assertEqual([model.hf_repo for model in found], ["org/new"])
            self.assertEqual(source, str(path))


if __name__ == "__main__":
    unittest.main()
