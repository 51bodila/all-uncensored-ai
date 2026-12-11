"""Lock the quant shape contract between data/models.json and the live page.

Lists.js reads computer quants as [size_gb, file_count] and phone quants as a
scalar size_gb. These tests fail if a future writer silently changes either side.
"""
import json
import unittest
from pathlib import Path

from uai import models as models_mod

DATA = Path(__file__).resolve().parent.parent / "data" / "models.json"


class SiteQuantShapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = json.loads(DATA.read_text(encoding="utf-8"))["models"]

    def test_computer_quants_are_size_and_file_count(self):
        for m in self.models:
            if m.get("platform") != "computer":
                continue
            for quant, value in (m.get("qs") or {}).items():
                with self.subTest(model=m["id"], quant=quant):
                    self.assertIsInstance(value, list)
                    self.assertEqual(len(value), 2)
                    self.assertIsInstance(value[0], (int, float))
                    self.assertIsInstance(value[1], int)

    def test_phone_quants_are_scalar_sizes(self):
        for m in self.models:
            if m.get("platform") != "phone":
                continue
            for quant, value in (m.get("qs") or {}).items():
                with self.subTest(model=m["id"], quant=quant):
                    self.assertIsInstance(value, (int, float))
                    self.assertNotIsInstance(value, bool)

    def test_parser_reads_both_shapes(self):
        sizes, _ = models_mod._parse_quants({"Q4_K_M": [5.6, 2]})
        self.assertEqual(sizes, {"Q4_K_M": 5.6})
        sizes, _ = models_mod._parse_quants({"Q4_K_M": 2.4})
        self.assertEqual(sizes, {"Q4_K_M": 2.4})


if __name__ == "__main__":
    unittest.main()
