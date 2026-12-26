import copy
import unittest
from unittest import mock

from scripts import update_models as updater


def board_row(author, score):
    return {"repo": author + "/Shared-8B", "link": (author + "/Shared-8B").lower(),
            "name": "Shared-8B", "author": author, "ugi": score, "natint": score,
            "w10": 8.0, "total": 8.0, "active": None, "foundation": False,
            "thinking": False, "release": None}


class LeaderboardIdentityTests(unittest.TestCase):
    def setUp(self):
        self.rows = [board_row("first", 80.0), board_row("second", 30.0)]
        self.model = {"name": "Shared-8B", "hf": "https://huggingface.co/quant/Shared-8B-GGUF",
                      "ugi": None, "natint": None, "untested": "not on leaderboard"}

    def test_ambiguous_name_does_not_replace_existing_scores(self):
        for rows in (self.rows, list(reversed(self.rows))):
            models = [copy.deepcopy(self.model)]
            self.assertEqual(updater.refresh_scores(models, rows), 0)
            self.assertEqual(models, [self.model])

    def test_exact_source_still_disambiguates_identical_names(self):
        model = dict(self.model, hf="https://huggingface.co/second/Shared-8B")
        self.assertEqual(updater.refresh_scores([model], self.rows), 1)
        self.assertEqual(model["ugi"], 30.0)

    def test_unique_name_fallback_still_refreshes_quantized_sources(self):
        model = copy.deepcopy(self.model)
        self.assertEqual(updater.refresh_scores([model], self.rows[:1]), 1)
        self.assertEqual(model["ugi"], 80.0)

    def discover(self, tags):
        repo = "quant/Shared-8B-GGUF"
        item = {"id": repo, "downloads": 50000, "tags": tags}
        info = {"siblings": [{"rfilename": "Shared-8B.Q4_K_M.gguf", "size": 4_000_000_000}]}
        with mock.patch.object(updater, "search_pool", return_value={repo: item}), \
                mock.patch.object(updater, "lookup_scored", return_value={}), \
                mock.patch.object(updater, "fetch_json", return_value=info):
            return updater.find_new([], self.rows, None)

    def test_discovery_keeps_unverified_scores_unknown(self):
        entries = self.discover([])
        self.assertTrue(entries)
        self.assertTrue(all(e["ugi"] is None and "untested" in e for e in entries))

    def test_discovery_uses_exact_base_model_tag(self):
        entries = self.discover(["base_model:quantized:second/Shared-8B"])
        self.assertTrue(entries)
        self.assertTrue(all(e["ugi"] == 30.0 for e in entries))


if __name__ == "__main__":
    unittest.main()
