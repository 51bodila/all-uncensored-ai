"""Validate data/models.json: the file users download through the app and the site renders.

These tests are offline and run against the real list, so a weekly update cannot ship
malformed entries or page stats that disagree with the models.
"""
import importlib.util
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "models.json"
spec = importlib.util.spec_from_file_location("update_models", ROOT / "scripts" / "update_models.py")
um = importlib.util.module_from_spec(spec)
spec.loader.exec_module(um)


class ModelListTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(DATA.read_text(encoding="utf-8"))
        cls.models = cls.doc["models"]

    def test_shape(self):
        self.assertIsInstance(self.doc, dict)
        self.assertIsInstance(self.doc.get("page"), dict)
        self.assertIsInstance(self.doc.get("models"), list)
        self.assertTrue(self.models, "the list must not be empty")

    def test_every_model_is_complete(self):
        for m in self.models:
            with self.subTest(model=m.get("id")):
                self.assertIsInstance(m.get("id"), str)
                self.assertTrue(m["id"], "id must not be empty")
                self.assertIn(m.get("platform"), ("computer", "phone"))
                self.assertIsInstance(m.get("gguf"), str)
                self.assertTrue(m["gguf"], "gguf repo must not be empty")
                self.assertIn(m.get("kind", "uncensored"), ("uncensored", "original"))
                self.assertIsInstance(m.get("qs"), dict)
                self.assertTrue(m["qs"], "a model needs at least one quant")

    def test_quant_sizes_are_positive(self):
        for m in self.models:
            for quant, value in m["qs"].items():
                with self.subTest(model=m["id"], quant=quant):
                    if isinstance(value, list):
                        self.assertTrue(value, "quant list must not be empty")
                        size = value[0]
                        self.assertIsInstance(value[1], int)
                        self.assertGreater(value[1], 0)
                    else:
                        size = value
                    self.assertIsInstance(size, (int, float))
                    self.assertNotIsInstance(size, bool)
                    self.assertGreater(size, 0)

    def test_ids_and_repos_are_unique(self):
        ids = [m["id"] for m in self.models]
        self.assertEqual(len(ids), len(set(ids)), "model ids must be unique")
        repos = [(m["platform"], m["gguf"]) for m in self.models]
        self.assertEqual(len(repos), len(set(repos)), "a repo must not appear twice on the same platform")

    def test_page_stats_match_models(self):
        stats = self.doc["page"].get("stats")
        self.assertIsInstance(stats, list)

        line = next((s for s in stats if re.match(r"^\d+ models\b", s)), None)
        self.assertIsNotNone(line, "missing the model count line")
        n, unc, orig = map(int, re.match(r"^(\d+) models: (\d+) uncensored and (\d+) originals", line).groups())
        uncensored = sum(1 for m in self.models if m.get("kind", "uncensored") != "original")
        self.assertEqual(n, len(self.models))
        self.assertEqual(unc, uncensored)
        self.assertEqual(orig, len(self.models) - uncensored)

        line = next((s for s in stats if re.match(r"^\d+ ready to use by API", s)), None)
        self.assertIsNotNone(line, "missing the API count line")
        self.assertEqual(int(re.match(r"^(\d+)", line).group(1)),
                         sum(1 for m in self.models if m.get("api")))

        laptop, phone = um.fit_counts(self.models)
        line = next((s for s in stats if re.match(r"^\d+ run on an 8 GB laptop", s)), None)
        self.assertIsNotNone(line, "missing the 8 GB laptop line")
        self.assertEqual(int(re.match(r"^(\d+)", line).group(1)), laptop)

        line = next((s for s in stats if re.match(r"^\d+ fit an 8 GB phone", s)), None)
        self.assertIsNotNone(line, "missing the 8 GB phone line")
        self.assertEqual(int(re.match(r"^(\d+)", line).group(1)), phone)


class FitCountsTest(unittest.TestCase):
    def model(self, platform, size, **kw):
        m = {"id": "%s-%s" % (platform, size), "platform": platform, "score": 5.0, "dl": 1,
             "qs": {"Q4_K_M": [size, 1]}, "uses": []}
        m.update(kw)
        return m

    def test_site_rules(self):
        models = [
            self.model("computer", 6.5),   # 6.5 + 1.5 = 8.0, fits
            self.model("computer", 6.6),   # over the 8 GB laptop
            self.model("phone", 3.6),      # exactly 45% of 8 GB
            self.model("phone", 3.7),      # over the 8 GB phone
        ]
        self.assertEqual(um.fit_counts(models), (1, 1))

    def test_phone_numeric_quant_shape(self):
        m = self.model("phone", 3.0)
        m["qs"] = {"Q4_K_M": 3.0}
        self.assertTrue(um.fits_phone_8gb(m))

    def test_finalize_refreshes_device_stats(self):
        doc = {"page": {"stats": [
            "9 models: 9 uncensored and 0 originals from their makers",
            "0 run on an 8 GB laptop",
            "0 fit an 8 GB phone",
            "0 ready to use by API",
            "Scores from the UGI Leaderboard, Oct 2026",
        ]}}
        models = [
            self.model("computer", 6.0, api=True),
            self.model("computer", 7.0),
            self.model("phone", 3.0),
            self.model("phone", 4.0),
        ]
        um.finalize(doc, models)
        stats = doc["page"]["stats"]
        self.assertEqual(stats[0], "4 models: 4 uncensored and 0 originals from their makers")
        self.assertEqual(stats[1], "1 run on an 8 GB laptop")
        self.assertEqual(stats[2], "1 fit an 8 GB phone")
        self.assertEqual(stats[3], "1 ready to use by API")

        before = list(stats)
        um.finalize(doc, models)
        self.assertEqual(doc["page"]["stats"], before, "finalize must be idempotent")


if __name__ == "__main__":
    unittest.main()
