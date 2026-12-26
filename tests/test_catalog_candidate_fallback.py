import datetime
import unittest
from unittest import mock

from scripts import update_models as updater


class CatalogCandidateFallbackTests(unittest.TestCase):
    def setUp(self):
        self.popular = "popular/Origin-8B-GGUF"
        self.backup = "backup/Origin-8B-GGUF"
        self.pool = {self.popular: {"downloads": 90000}, self.backup: {"downloads": 30000}}
        self.valid = {"siblings": [{"rfilename": "Origin-8B.Q4_K_M.gguf", "size": 4_000_000_000}]}

    def run_discovery(self, first, originals=False):
        calls = []

        def fetch(url, timeout=30):
            calls.append(url)
            if self.popular in url:
                if isinstance(first, Exception):
                    raise first
                return dict(first)
            return dict(self.valid)

        with mock.patch.object(updater, "search_pool", return_value=self.pool), \
                mock.patch.object(updater, "lookup_scored", return_value=self.pool if originals else {}), \
                mock.patch.object(updater, "fetch_json", side_effect=fetch):
            if originals:
                now = datetime.datetime(2026, 12, 14, tzinfo=datetime.timezone.utc)
                row = {"repo": "Qwen/Origin-8B", "link": "qwen/origin-8b", "name": "Origin-8B",
                       "author": "Qwen", "foundation": True, "total": 8.0, "active": None,
                       "release": now, "ugi": 30.0, "natint": 30.0, "w10": 8.0, "thinking": False}
                entries = updater.find_originals([], [row], None, max_new=1, now=now)
            else:
                entries = updater.find_new([], [], None, max_new=1)
        return entries, calls

    def test_falls_back_when_most_popular_repo_has_no_usable_quant(self):
        entries, calls = self.run_discovery({"siblings": []})
        self.assertEqual({e["gguf"] for e in entries}, {self.backup})
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(entries), 2)  # one logical model, on computer and phone

    def test_falls_back_when_most_popular_repo_is_unavailable(self):
        entries, calls = self.run_discovery(RuntimeError("temporary API failure"))
        self.assertEqual({e["gguf"] for e in entries}, {self.backup})
        self.assertEqual(len(calls), 2)

    def test_keeps_most_popular_usable_repo_without_extra_requests(self):
        entries, calls = self.run_discovery(self.valid)
        self.assertEqual({e["gguf"] for e in entries}, {self.popular})
        self.assertEqual(len(calls), 1)

    def test_original_model_discovery_uses_the_same_fallback(self):
        entries, calls = self.run_discovery({"siblings": []}, originals=True)
        self.assertEqual({e["gguf"] for e in entries}, {self.backup})
        self.assertEqual({e["kind"] for e in entries}, {"original"})
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
